# aibox-runner

Tiến trình Python giữ `aibox-engine`, lấy cấu hình từ API, chạy **luật** trên track, đẩy bbox lên MQTT và gửi sự kiện
(ảnh JPEG đã vẽ) về API. Hợp đồng: `docs/ARCHITECTURE.md` §3–§6.

```
API /runtime/config ──> runner ──stdin JSON (model/camera/del/snap)──> engine
                          ^  └── stdout JSON (boxes/attr/snap/camstate/models/stat) ──┘
                          ├─> MQTT aibox/camera/<id>/metadata (LiveView)
                          ├─> POST /api/v1/events (spool đĩa khi API lỗi)
                          ├─> POST /api/v1/runtime/counters (60 s, spool đĩa)
                          └─> POST /api/v1/runtime/status (10 s)
```

## Chạy

Trên box (systemd): `ExecStart=/opt/aibox/venv/bin/python -m aibox_runner`, `WorkingDirectory=/opt/aibox/runner`,
`EnvironmentFile=/etc/aibox/aibox.env`.

| Biến | Mặc định | |
|---|---|---|
| `AIBOX_API_URL` | `http://127.0.0.1:8000` | |
| `AI_WORKER_USERNAME` / `AI_WORKER_PASSWORD` | – | đăng nhập `POST /api/v1/auth/login`, tự đăng nhập lại khi 401 |
| `AIBOX_WORKER_TOKEN` | – | (tuỳ chọn) bearer token tĩnh, bỏ qua đăng nhập |
| `AIBOX_MQTT_HOST` / `AIBOX_MQTT_PORT` | `127.0.0.1` / `1883` | |
| `MQTT_USERNAME` / `MQTT_PASSWORD` | – | broker bắt buộc auth (`AIBOX_MQTT_USER/PASS` cũng nhận) |
| `MQTT_TOPIC_PREFIX` | `aibox` | |
| `AIBOX_ENGINE_BIN` | `/opt/aibox/engine/build/aibox-engine` | |
| `AIBOX_MODELS_DIR` | `/var/lib/aibox/models` | đường dẫn `files` trong manifest được ghép vào đây |
| `AIBOX_SPOOL_DIR` | `/var/lib/aibox/runner` | `events/{pending,sent,rejected}`, `counters/{pending,sent,rejected}` + `counters/today.json`, `config.json` (cache), `probe.json`, `health.json` |
| `AIBOX_SNAP_DIR` | `/dev/shm/aibox` | ảnh nhân viên tạm cho lệnh `embed` |
| `AIBOX_LOG_LEVEL` | `INFO` | |

CLI: `--env-file PATH` (mặc định `/etc/aibox/aibox.env` nếu đọc được; biến môi trường tiến trình ưu tiên hơn file),
`--engine-cmd "..."`, `--fake-engine PATH`, `--api-url`, `--spool-dir`, `--snap-dir`, `--models-dir`, `--mqtt-host`,
`--mqtt-port`, `--no-mqtt`, `--log-level`.

### Thử trên PC (không cần pi6, không cần Postgres)

```bash
cd runner
pip install -r requirements.txt
python tools/fake_api.py --port 18000 --out var/fake_api          # API giả: config demo, lưu sự kiện + ảnh
AIBOX_API_URL=http://127.0.0.1:18000 AI_WORKER_USERNAME=x AI_WORKER_PASSWORD=y \
  python -m aibox_runner --env-file none --engine-cmd "python tools/fake_engine.py" --no-mqtt --spool-dir var/runner
python -m pytest tests -q                                          # hoặc từ thư mục gốc: python -m pytest runner/tests -q
```

`tools/fake_engine.py` nói đúng giao thức §5: người đi qua lại, xe chạy vào rồi đỗ, lửa định kỳ (nếu cam yêu cầu lớp
fire/smoke), attr `face_emb`/`plate` khi có model crop tương ứng, trả `snap` bằng JPEG sinh ra, trả `embed`.
`FAKE_FAIL_MODELS=id1,id2` để giả lập model nạp lỗi.

## Cấu trúc

| File | Vai trò |
|---|---|
| `config.py` | Settings từ env/env-file/CLI |
| `api.py` | httpx client: login, `runtime/config`, `runtime/status`, `events`, `pending-faces`, `face-embeddings`; `ApiError.retryable` |
| `protocol.py` | parse dòng stdout của engine → dataclass; `dumps` lệnh |
| `capabilities.py` | rule `requires` → chọn model (set cover tham lam: model phủ nhiều khả năng nhất, rồi rẻ nhất), kéo theo `after`/`crop_of`; `conf` = min confidence các rule của cam; `fps` = max fps rule, chặn bởi `cameras[].fps` |
| `engine.py` | spawn engine (`MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_ARENA_MAX=2`), restart backoff 1→30 s, gửi phần chênh lệch model/camera/del, phát lại toàn bộ sau restart, chờ `snap`/`embed` |
| `rules/` | luật theo `type` (bảng dưới) |
| `events.py` | snap → vẽ (Pillow, `annotate.py`) → spool `pending/` → POST; 4xx → `rejected/` (+`.error.txt`); 409 = đã có; 5xx/mạng/401/403/408/429 → thử lại 10 s |
| `mqtt.py` | LiveView payload (ẩn track tới khi conf ≥ 0.3 rồi giữ suốt track), nghe `aibox/config/changed` |
| `counters.py` | §8.2: bucket theo (rule, phút UTC) trong RAM → mỗi 60 s spool `counters/pending` rồi POST `/runtime/counters`; gửi xong chuyển `sent/` (không gửi lại delta), 4xx → `rejected/`, file > 7 ngày bị bỏ; lúc tắt gửi cả phút dở; tổng "hôm nay" (nửa đêm địa phương) cho texts |
| `faces.py` | ảnh NV chờ → engine `embed` → POST embedding (chỉ khi model embedding đã nạp) |
| `runner.py` | ghép tất cả; poll config 60 s + ngay khi có MQTT `aibox/config/changed` (payload `{entity, action, id, ts}` không cần đọc, gom các thông báo dồn dập 0.5 s); status 10 s |

## Luật (`ai_rules.type`)

Chung: `confidence` (có trễ: track đã đạt ngưỡng thì giữ tới khi mất track), `cooldown_s` (mặc định 30, **mỗi rule**
tối đa 1 sự kiện / cửa sổ), `track_cooldown_s` (mặc định max(cooldown_s, 300), mỗi (rule, track) 1 sự kiện),
`schedule` `[{days:[0..6] (0 = Thứ Hai), start:"HH:MM", end:"HH:MM"}]` theo giờ địa phương của box (end ≤ start = qua
đêm), `polygon` (không có = cả khung; điểm chân = giữa cạnh dưới bbox), `classes`, `fps`, `notify`, `severity`.
Box `held=true` không bao giờ tạo sự kiện. Mặc định trong runner trùng với `catalog.yaml` của API (API vốn đã điền
đủ mặc định vào `config`); `event_type` lấy từ `rules[].event_type` của API, thiếu thì dùng bảng dưới.

| type | event_type | Tham số riêng (mặc định) | Hành vi |
|---|---|---|---|
| `intrusion` | `intrusion` | `min_duration_s` 1 | chân trong vùng ≥ min_duration_s (ra ngoài < 1 s không reset) |
| `crowd_count` | `crowd` | `max_count` 10, `sustain_s` 0 (tên cũ `min_duration_s`) | số track trong vùng > max_count liên tục ≥ sustain_s ("Tụ tập đông người"); extra `{count, max_count, sustain_s?}`; texts `"<tên> · Trong vùng: n/max"`; thống kê phút: max/avg số người trong vùng (mỗi frame, bỏ box `held`) |
| `line_cross` | `line_cross` | `line` [A,B], `classes` [person] (thêm bicycle/car/motorbike/bus/truck), `direction` both/a_to_b/b_to_a, `wrong_way` false, `cooldown_s` 5 | `wrong_way` (direction ≠ both = chiều được phép): chỉ báo khi đi ngược, title "Đi ngược chiều", warning, extra `{wrong_way, allowed_direction}`; mọi lượt đếm thêm theo lớp (`by_class` trong thống kê phút, extra `object_class`). Chân cắt đoạn AB. `a_to_b` = từ bên trái sang bên phải của vector A→B nhìn trên màn hình (line vẽ trái→phải: từ trên xuống). Đếm mọi lần cắt cả 2 chiều (không phụ thuộc `direction`/cooldown; bỏ box `held`); extra `{direction, count_a_to_b, count_b_to_a}`; texts `"<tên>: Vào n · Ra m"` (từ nửa đêm); thống kê phút in = A→B, out = B→A |
| `loitering` | `loitering` | `dwell_s` 60 | ở trong vùng ≥ dwell_s (ra < 5 s không reset) |
| `vehicle_detect` | `vehicle` | `classes` [car, motorbike, bus, truck], `min_duration_s` 0 | xe trong vùng |
| `illegal_parking` | `illegal_parking` | `classes` [car, bus, truck], `dwell_s` 300, `max_move` 0.05 | xe đứng yên (tâm dịch < max_move) trong vùng ≥ dwell_s |
| `face_recognition` | `face` | `similarity` 0.5, `alert_on` stranger/known/vip/blacklist/all (stranger), `min_votes` 3, `min_quality` 0.3 (mặt nghiêng q≈0 không bỏ phiếu) | mỗi `face_emb` bỏ phiếu cho NV có cosine cao nhất ≥ similarity hoặc "lạ"; đa số (> ½ cho NV) quyết định; nhãn bbox = tên NV / "Người lạ"; `category` blacklist luôn báo (critical), vip = info; kèm ảnh `face_crop` |
| `face_attendance` | `attendance` | `mode` both/check_in/check_out, `checkin_event` true, `similarity`, `min_votes` 3 | cùng phiếu khuôn mặt; NV `staff` → `attendance.py` (giờ vào = lần đầu, giờ ra = lần cuối trong ngày, +1 lượt/track); điểm danh vào đầu ngày → sự kiện (ảnh + face crop); blacklist → critical |
| `unauthorized_person` | `unauthorized` | `allowed_employees` [], `allowed_departments` [], `allow_vip` true, `alert_unknown` true, `unknown_timeout_s` 10, `cooldown_s` 5 | người trong vùng: người lạ / danh sách đen / không có quyền / chưa nhận diện sau timeout → 1 sự kiện/track, extra `reason` |
| `staff_absent` | `staff_absent` | `min_people` 1, `absent_s` 300, `present_s` 5, `report_return` true | < min_people trong vùng liên tục absent_s (trong lịch) → 1 sự kiện/lần vắng; đủ người liên tục present_s → hết vắng (+ sự kiện info `returned`, `absent_s`) |
| `plate_recognition` | `plate` | `alert_on` all/blacklist/unknown (blacklist), `min_reads` 3, `min_text_conf` 0.5 | chuẩn hoá (hoa, bỏ `-` `.` khoảng trắng), bỏ phiếu theo conf; đủ min_reads với đa số > ½ hoặc khi track mất; `unknown` = không thuộc danh sách trắng; nhãn `30A-123.45` |
| `fire_smoke` | `fire_smoke` | `min_frames` 3, `confidence` 0.4, `cooldown_s` 60 | fire/smoke trên ≥ min_frames frame liên tiếp; severity critical |

## Hợp đồng với API (JSON runner tiêu thụ/gửi)

`GET /api/v1/runtime/config` (chấp nhận cả bọc `{data: ...}`):
```json
{"version": 3,
 "cameras": [{"id": 3, "code": "c3", "name": "Cổng", "rtsp_url": "rtsp://127.0.0.1:8554/restream/c3",
              "source_url": "rtsp://...", "is_active": true, "fps": 10,
              "codec": "h264", "width": 1920, "height": 1080}],
 "rules": [{"id": 12, "camera_id": 3, "type": "intrusion", "is_enabled": true, "name": "Cổng sau",
            "config": {"polygon": [{"x": 0.1, "y": 0.2}], "confidence": 0.5, "cooldown_s": 30}, "requires": ["detect:person"]}],
 "models": [{"id": "person_det", "type": "yolo_det", "stage": "frame", "files": {"2": "a.cix"}, "input": {...},
             "output": {...}, "classes": ["person"], "provides": ["detect:person"], "cost_ms": 2.2,
             "crop_of": [...], "after": "...", "fps": 2}],
 "employees": [{"id": 1, "name": "Nguyễn Văn A", "code": "NV01", "embeddings": [[0.01, ...]]}],
 "plates": [{"plate": "30A12345", "list": "white|black", "owner": "..."}],
 "settings": {}}
```
- `cameras[].codec/width/height` **tuỳ chọn**; thiếu thì runner `ffprobe` `rtsp_url` (cache `probe.json`), probe lỗi thì gửi
  lệnh `camera` không có 3 trường này.
- `rules[].requires` (catalog), `rules[].event_type` được dùng; nếu `config.classes` có giá trị thì `detect:*` thu hẹp theo
  các lớp đó (catalog liệt kê mọi lớp xe). `rules[].name` tuỳ chọn.
- `models` = manifest có đủ file, đường dẫn tuyệt đối (tương đối thì ghép `AIBOX_MODELS_DIR`). Runner gửi lệnh `model`
  cho **mọi** model trong danh sách (API chỉ coi model khả dụng sau khi runner báo trong `models_loaded`); việc chọn
  model cho từng camera chỉ quyết định model nào chạy trên camera đó.
- `version` chỉ để log/báo lại trong status.
- Camera không có rule bật nào → không gửi cho engine (không tốn NPU).

`POST /api/v1/runtime/status` (mỗi 10 s):
```json
{"ts": "2026-10-15T03:00:00.000Z", "runner_version": "0.1.0", "config_version": 3,
 "engine": {"decoded_fps": 320.1, "processed_fps": 318.0, "npu_busy": 0.86, "e2e_p50_ms": 37, "...": "...",
            "running": true, "restarts": 0},
 "cameras": {"3": {"up": true, "fps": 10, "decoded_fps": 10, "restarts": 0, "error": null, "running": true}},
 "models_loaded": ["person_det"], "models_failed": {"vehicle_det": "file not found"},
 "rules": {"12": {"camera_id": "3", "type": "intrusion", "active": true, "missing": []}},
 "events": {"created": 1, "uploaded": 1, "failed": 0, "skipped": 0, "no_image": 0, "pending": 0, "rejected": 0},
 "mqtt": {"connected": true, "published": 100, "dropped": 0}}
```

`POST /api/v1/runtime/counters` (mỗi 60 s, các phút đã xong; API upsert theo (rule_id, bucket_start) **cộng dồn**):
```json
{"items": [{"rule_id": 2, "camera_id": 1, "bucket_start": "2026-10-15T03:00:00Z", "in_count": 5, "out_count": 3,
            "max_count": 0, "avg_count": 0.0, "samples": 0}]}
```
Khung hình đến muộn cho phút đã gửi → thêm một item delta nhỏ cùng `bucket_start` (đúng vì API cộng dồn).
line_cross thêm `"by_class": {"car": {"in": 2, "out": 1}}` (chỉ khi có lượt vượt).

`POST /api/v1/runtime/attendance` (mỗi 15 s, chỉ bản ghi thay đổi; `attendance/state.json` giữ trạng thái tích luỹ, API lỗi
→ gửi lại sau, 4xx → bỏ):
```json
{"items": [{"employee_id": 11, "date": "2026-10-15", "first_seen": "2026-10-15T01:05:00.000Z",
            "last_seen": "2026-10-15T10:30:00.000Z", "first_camera_id": 3, "last_camera_id": 4,
            "first_event_id": "r9-cam3-t4-1760490300000", "counts": {"3": 2, "4": 1}, "rule_id": 9}]}
```

`POST /api/v1/events` (§6; `image_base64` bỏ đi khi không có snap):
```json
{"source_event_id": "r12-cam3-t17-1760000000123", "camera_code": "c3", "ai_rule_id": 12,
 "event_type": "intrusion", "severity": "warning", "occurred_at": "2026-10-15T03:00:00.123Z", "image_base64": "...",
 "details": {"title": "Xâm nhập vùng cấm", "rule_type": "intrusion", "track_id": 17, "class": "person",
             "confidence": 0.82, "bbox": {"x": 0.1, "y": 0.2, "w": 0.05, "h": 0.2}, "extra": {}}}
```
`track_id`, `class`, `bbox` có thể `null` (vd. crowd: track null, bbox = hộp bao các người). API nên trả 409 khi trùng
`source_event_id` (runner coi là đã gửi).

Ảnh nhân viên:
- `GET /api/v1/runtime/pending-faces` → `[{"id": 5, "employee_id": 1, "image_url": "/storage/...", "image_path":
  "/var/lib/aibox/storage/...", "status": "pending"}]` (đọc `image_path` trực tiếp, không có thì tải `image_url`), tối đa
  20 ảnh/lượt mỗi 30 s, chỉ khi model embedding đã nạp. Engine không trả lời `embed` → dừng lượt, thử lại sau.
- `POST /api/v1/runtime/face-embeddings` `{"items": [{"face_id": 5, "status": "ok", "embedding": [...], "error": null},
  {"face_id": 6, "status": "no_face", "embedding": null, "error": "no_face"}]}`. API publish `config/changed` → runner
  tải lại config để nhận `employees[].embeddings` mới.

## Bổ sung giao thức engine mà runner dùng (ngoài §5)

- `attr` nên có thêm `"cls"` (track chỉ duy nhất theo cam **và lớp**). Thiếu `cls`: `face_emb` coi là `person`;
  `plate` gán cho track xe cùng id thấy gần nhất.
- `attr` có thể có `"ts"` (ms); thiếu thì dùng ts của frame `boxes` gần nhất.
- Lệnh `{"cmd":"embed","req":"face-5","path":"/dev/shm/aibox/face-5.jpg","model":"face_emb"}` → trả
  `{"t":"embed","req":"face-5","ok":true,"vec":[...]}` hoặc `{"ok":false,"error":"no_face"}` (chạy face_det + model
  embedding trên ảnh tĩnh). Runner chờ 5 s.
- Không có lệnh gỡ model: model không còn cam nào dùng vẫn nạp nhưng không chạy.

## MQTT LiveView (`aibox/camera/<id>/metadata`)

```json
{"camera_id": 3, "timestamp": 1760000000.123, "event_type": "aibox",
 "bounding_boxes": [{"x":0.1,"y":0.2,"w":0.05,"h":0.2,"label":"person 17","confidence":0.82,"class_id":0,
                     "color":"#ef4444","track_id":17}],
 "polygons": [{"points":[{"x":0.2,"y":0.2}, ...],"label":"Xâm nhập vùng cấm","color":"#f59e0b","rule_id":12,"type":"intrusion"}],
 "texts": [{"x":0.01,"y":0.05,"text":"Đếm người: 4/10","color":"#ffffff","bgColor":"#00000099"}],
 "labels": ["person"], "alert": true}
```
Line = polygon 2 điểm. Màu box đỏ `#ef4444` khi track đang vi phạm một luật; vùng chuyển đỏ khi có vi phạm.
Nhãn: `"person 17"`, tên NV, biển số định dạng. Web tự thêm % confidence. Frame rỗng đầu tiên luôn được gửi để xoá overlay.
