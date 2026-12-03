# ATIN AI Box — kiến trúc & hợp đồng giữa các phần

Box AI all-in-one trên Orange Pi 6 (CIX P1: NPU Zhouyi 3 lõi, VPU mvx, 12 core ARM, 8 GB). Cắm nguồn + mạng → vào web
`http://192.168.82.243` (IP tĩnh mặc định) → thêm camera RTSP → bật chức năng AI theo camera → xem liveview + sự kiện,
nhận cảnh báo Telegram.

Nguyên tắc: **ít chức năng mà chắc**, **dùng chung model**, **luồng trước – model sau** (model mới = thả file `.cix` +
khai báo trong `models/manifest.yaml`, không sửa code).

## 1. Thành phần & tiến trình (native, systemd, không Docker)

| Thư mục | Tiến trình | Ngôn ngữ | Vai trò |
|---|---|---|---|
| `engine/` | `aibox-engine` (con của runner) | C++17 | Decode (ffmpeg + VPU), lập lịch model, NPU (NOE), ByteTrack, model crop theo track. **Chỉ "nhìn"**, không có luật nghiệp vụ. |
| `runner/` | `aibox-runner.service` | Python 3 | Giữ engine, lấy cấu hình từ API, chạy **luật** (vùng cấm, đếm/tụ tập, vượt line/ngược chiều, lảng vảng, đỗ xe, vắng mặt, khuôn mặt/điểm danh/người không được phép, biển số, cháy) trên track, đẩy bbox lên MQTT, tạo sự kiện (ảnh) gửi API. |
| `api/` | `aibox-api.service` (uvicorn, 1 worker) | Python FastAPI | REST cho web, Postgres, lưu ảnh, danh mục chức năng + ngân sách NPU, hệ thống (IP/giờ/reboot/backup), Telegram, dọn dữ liệu cũ. |
| `web/` | (tĩnh, nginx) | React + Vite + TS | Giao diện quản lý box (tiếng Việt). |
| `deploy/` | postgres, mosquitto, nginx, `aibox-go2rtc.service` | — | Cài đặt, cấu hình dịch vụ, script root. |

```
Camera RTSP ──> go2rtc (kéo 1 lần/cam) ──rtsp://127.0.0.1:8554/cam_<id>──> engine ──stdout JSON──> runner
                    └──> web xem video (MSE qua nginx /go2rtc/)                                   │
runner ──MQTT 127.0.0.1:1883  aibox/camera/<id>/metadata──> mosquitto ──ws /ws──> web (vẽ bbox)    │
runner ──POST /api/v1/events (JPEG base64)──> api ──> Postgres + /var/lib/aibox/storage ──> web   │
api ──Telegram (nếu rule bật notify)                                                                │
api ──MQTT aibox/config/changed──> runner ──GET /api/v1/runtime/config──> stdin JSON──> engine ◄──┘
runner ──POST /api/v1/runtime/status (mỗi 10 s: stats engine, model đã nạp, trạng thái cam)──> api
```

Cổng: nginx :80 (web + `/api` + `/storage` + `/go2rtc/` + `/ws`), api :8000 (127.0.0.1), go2rtc :1984/:8554 (127.0.0.1),
mosquitto :1883 (127.0.0.1) + :9001 websocket (127.0.0.1, qua nginx), postgres :5432 (127.0.0.1).

Đường dẫn trên box: code `/opt/aibox`, dữ liệu `/var/lib/aibox` (`storage/`, `models/`, `backup/`), cấu hình
`/etc/aibox/aibox.env` (chmod 600), log journald.

## 2. Model manifest — `models/manifest.yaml`

Mỗi model khai báo **khả năng (capabilities)** nó cung cấp. Chức năng chỉ yêu cầu khả năng, không yêu cầu model cụ thể →
một detector COCO cung cấp cả `detect:person` lẫn `detect:car` thì chỉ chạy **một lần** cho mọi chức năng cần người hoặc xe.

```yaml
models:
  - id: coco6_det                       # duy nhất; 1 detector COCO dùng chung cho người + xe
    type: yolo_det                      # loại decoder trong engine: yolo_det | face_det | embedding | ocr_ctc | classify
    stage: frame                        # frame: mọi frame (theo fps cam) | crop: trên ảnh cắt track | lowfps: toàn khung tần suất thấp
    files: {2: yolo11n_coco6_640x384_b2_mix.cix, 4: ..._b4_mix.cix, 8: ..._b8_mix.cix}   # batch -> file (tương đối với models/)
    input: {width: 640, height: 384, layout: NHWC, dtype: uint8, letterbox: true}
    output: {format: yolo11_normboxes_int8}  # [B, 4+num_classes, N], box đã chuẩn hoá trong graph
    classes: [person, bicycle, car, motorbike, bus, truck]   # thứ tự kênh output
    provides: [detect:person, detect:bicycle, detect:car, detect:motorbike, detect:bus, detect:truck]
    cost_ms: 2.1                        # ms NPU / frame ở batch lớn nhất (đo bằng npubench)
  - id: face_det                        # yolov8n-face 320, 5 điểm mốc
    type: face_det
    stage: crop
    crop_of: [person]                   # chạy trên crop track lớp này
    files: {1: yolov8n_face_p2_320_b1.cix, 8: yolov8n_face_p2_320_b8.cix}
    input: {width: 320, height: 320, layout: NHWC, dtype: uint8, letterbox: true}
    output: {format: yolov8_face_p1}    # [B, 20, N]: x1,y1,x2,y2 (chuẩn hoá), score, 5 x (kx, ky, kvis)
    provides: [face:detect]
    cost_ms: 1.2                        # ms / crop
  - id: face_emb                        # ArcFace w600k_r50 INT16
    type: embedding
    stage: crop
    after: face_det                     # input = crop khuôn mặt từ face_det (căn theo 5 điểm, 112x112)
    files: {1: arcface_b1_int16.cix, 8: arcface_b8_int16.cix}
    input: {width: 112, height: 112, layout: NCHW, dtype: int16}
    output: {dim: 512}
    provides: [face:embed]
    cost_ms: 5.4
  - id: plate_det
    type: yolo_det
    stage: crop
    crop_of: [car, motorbike, bus, truck]
    files: {1: plate_det_320.cix}
    classes: [plate]
    provides: [plate:detect]
  - id: plate_ocr
    type: ocr_ctc
    stage: crop
    after: plate_det
    files: {1: plate_ocr_vn.cix}
    output: {charset: "0123456789ABCDEFGHKLMNPRSTUVXYZ-."}
    provides: [plate:read]
  - id: fire_smoke
    type: yolo_det
    stage: lowfps
    fps: 2
    files: {4: fire_smoke_640.cix}
    classes: [fire, smoke]
    provides: [detect:fire, detect:smoke]
```

Model **khả dụng** = mọi file trong `files` tồn tại trong thư mục models (API kiểm tra) **và** engine nạp được (runner báo
qua `/runtime/status`). Model crop/lowfps chỉ chạy cho camera có chức năng cần.

(Ví dụ trên là bản v0.2; bản đang chạy: `models/manifest.yaml`.)

### 2.1 Định tuyến mô hình theo pipeline (2026-10-23, thay "một detector COCO dùng chung")

| Pipeline | Chức năng | Mô hình | fps tối đa (`fps_max`) |
|---|---|---|---|
| Khuôn mặt | face_recognition, face_attendance, unauthorized_person, tailgating | head_det → face_det → face_emb | 20 |
| Xe / biển số | plate_recognition, vehicle_access, speed, illegal_parking, vehicle_detect, parking_occupancy, line_cross / heatmap với lớp xe | vehicle_det (car, motorbike) → plate_det → plate_ocr | 20 |
| Người | intrusion, loitering, crowd_count, person_down, queue, staff_absent, line_cross / heatmap với lớp người | coco6_det, **chỉ lớp person** | 15 |
| Cháy / khói | fire_smoke | fire_smoke | 15 |

- **Một engine** cho cả box; mỗi camera **giải mã một lần** (tối đa 1080p) và chỉ chạy mô hình mà chức năng bật trên nó
  cần; track riêng theo từng mô hình / lớp; khung của mọi camera được gom batch theo từng mô hình (luồng gather).
- **fps theo mô hình**: aibox-core tính `model_fps` cho từng detector của camera = min(`fps_max` của mô hình, fps cao nhất
  mà các luật dùng mô hình đó đặt — bỏ trống = "theo camera" = `fps_max`, fps của camera, fps nguồn). Camera giải mã ở
  fps lớn nhất trong số đó (`"fps"` của lệnh camera); engine cho mỗi detector chạy đúng phần khung của nó bằng cổng tín
  dụng (`engine/src/rate.hpp`: ví dụ mặt 20 + người 15 → coco6 chạy 3/4 khung). Ở khung mô hình bỏ qua, track của lần
  chạy trước được xuất lại dưới dạng `held` (không có rx..rh) nên đối tượng không nhấp nháy; luật coi như track đang giữ.
  `stat.per_cam[cam].models` = fps thực của từng mô hình; `/runtime/status` camera: `model_fps` (thực) + `model_fps_plan`.
- **Crop** vẫn theo sự kiện: mặt gom 1 s lấy đầu "good" tốt nhất; biển số chỉ cho xe trong vùng, theo plate interval.
- **Lớp**: coco6 chỉ `provides: [detect:person]` → engine chỉ giải mã / track lớp person (5 kênh xe bỏ qua). vehicle_det
  có 2 lớp `car` (gồm xe buýt, xe tải) và `motorbike`; không còn bus / truck / bicycle. Cấu hình luật cũ có bus / truck
  được đọc là `car`, bicycle bị bỏ (aiboxd `NormalizeClasses` khi lưu + khi tính yêu cầu; aibox-core `normalize_classes`).
  Web chỉ còn Ô tô / Xe máy (+ Người cho line / heatmap).
- **Fallback duy nhất**: chức năng khuôn mặt yêu cầu `detect:head|detect:person` — dùng head_det; chỉ khi box **không có**
  head_det (thiếu file hoặc nạp lỗi) mới dùng khung person của coco6. Xe không có fallback (coco6 không còn lớp xe):
  thiếu vehicle_det thì các chức năng xe "chưa khả dụng".
- **Camera trộn** (vd. face_recognition + intrusion) — **chưa xử lý** (luật khuôn mặt giữ nguyên): khi luật khuôn mặt
  dùng head_det, khung person của coco6 trên cùng camera vẫn là lớp khuôn mặt với aibox-core (engine cắt mặt trên track
  person nếu không có `crop_only person`, LiveView ghi "Người lạ"). Cần sửa riêng ở phần khuôn mặt.
- **Luật trong aibox-core** (C3, đủ 19 loại): ngữ nghĩa như `runner/aibox_runner/rules/*`; khác biệt do định tuyến:
  lớp mặc định xe = `car`, `motorbike` (illegal_parking / parking_occupancy: `car`); "hai track một xe" (car ↔ truck
  của coco6) giờ là car ↔ motorbike; fire_smoke đếm `min_frames` trên khung của pipeline riêng (tới 15 fps, không còn
  2 fps). Giới hạn bộ nhớ (Python không có): polygon ≤ 256 đỉnh (bỏ đỉnh NaN/inf), ≤ 64 chuỗi biển khác nhau mỗi xe,
  ≤ 4096 biển trong bộ chống trùng, ≤ 10000 xe "trong bãi" (vehicle_access), ≤ 256 chỗ đỗ đã mất track
  (illegal_parking), ≤ 4096 lần phát hiện cháy trong cửa sổ, ≤ 20000 bucket đếm trong RAM.
- **Ngân sách NPU** (aiboxd `ComputeBudget`): detector = `cost_ms` × `model_fps` của nó; mô hình crop = `cost_ms` ×
  `crop_rate` (crop/giây/camera, manifest). `cost_ms` đo trên pi6 trong chính engine (NPU busy / khung xử lý).

## 3. Danh mục chức năng — `api/app/functions/catalog.yaml`

Một **chức năng** (= `ai_rules.type`) = luật trong runner + khả năng cần + tham số. API trả catalog kèm `available`
(đủ model hay chưa). Web sinh form từ `params`.

| type | Tên | requires | Tham số chính (`ai_rules.config`) | event_type |
|---|---|---|---|---|
| `intrusion` | Xâm nhập vùng cấm | detect:person | polygon, confidence, min_duration_s, cooldown_s | `intrusion` |
| `crowd_count` | Đếm người / mật độ (tụ tập) | detect:person | polygon (tuỳ chọn), confidence, max_count, sustain_s (số người > max_count liên tục ≥ sustain_s mới báo; 0 = báo ngay), cooldown_s | `crowd` |
| `line_cross` | Vượt line / đếm vào–ra | detect:person (hoặc detect:<lớp> theo `classes`) | line, classes (person/bicycle/car/motorbike/bus/truck, mặc định [person]), direction (both/a_to_b/b_to_a), wrong_way (bool: direction = chiều được phép, chỉ báo khi đi ngược — "Đi ngược chiều", warning), confidence, cooldown_s | `line_cross` |
| `loitering` | Lảng vảng | detect:person | polygon, confidence, dwell_s | `loitering` |
| `vehicle_detect` | Phát hiện xe trong vùng | detect:car… | polygon, classes, confidence, cooldown_s | `vehicle` |
| `illegal_parking` | Đỗ xe trái phép | detect:car… | polygon, classes, confidence, dwell_s | `illegal_parking` |
| `face_recognition` | Nhận diện khuôn mặt | detect:person, face:detect, face:embed | similarity, alert_on (stranger/known/vip/blacklist/all; danh sách đen **luôn** báo, critical; VIP = info), polygon (tuỳ chọn) | `face` |
| `plate_recognition` | Nhận diện biển số | detect:car…, plate:detect, plate:read | alert_on (all/blacklist/unknown), polygon (tuỳ chọn) | `plate` |
| `fire_smoke` | Cháy / khói | detect:fire, detect:smoke | confidence, min_frames, cooldown_s | `fire_smoke` |
| `staff_absent` | Vắng mặt tại vị trí | detect:person | polygon (tuỳ chọn), min_people (1), absent_s (300), present_s (5), report_return (true), schedule | `staff_absent` |
| `face_attendance` | Điểm danh khuôn mặt | detect:person, face:detect, face:embed | mode (both/check_in/check_out), checkin_event (true), similarity, polygon (tuỳ chọn) | `attendance` |
| `unauthorized_person` | Người lạ / không được phép vào vùng | detect:person, face:detect, face:embed | polygon (tuỳ chọn), allowed_employees (kind `employees`), allowed_departments (kind `departments`; cả hai rỗng = mọi người đã đăng ký được phép), allow_vip (true), alert_unknown (true), unknown_timeout_s (10), similarity, cooldown_s (5) | `unauthorized` |

Kiểu tham số (`kind`): number | slider | select | bool | polygon | line | classes | schedule | **employees** (danh sách id
nhân viên, web: chọn nhiều có tìm kiếm) | **departments** (danh sách tên phòng ban). Chức năng có tham số `classes`
chỉ cần `detect:<lớp>` của các lớp đã chọn (vd. line_cross đếm ô tô cần `detect:car`, không cần `detect:person`):
API kiểm tra model theo `catalog.rule_requires(function, config)` và gửi `requires` đã thu hẹp trong `/runtime/config`.

**Danh sách người (watchlist)**: `employees.category` = `staff` (nhân viên, mặc định) | `vip` | `blacklist`. Người trong
danh sách đen luôn gây cảnh báo critical ở mọi chức năng khuôn mặt; điểm danh chỉ ghi cho `staff`; `unauthorized_person`
cho phép VIP khi `allow_vip`.

Tham số chung mọi chức năng: `confidence` (0–1), `cooldown_s` (mặc định 30), `schedule` (danh sách
`{days:[0..6], start:"HH:MM", end:"HH:MM"}`, rỗng = luôn chạy), `notify` (bool, gửi Telegram), `fps` (giới hạn fps xử lý
camera, mặc định 10). Toạ độ polygon/line chuẩn hoá 0–1 theo khung hình: `[{"x":0.1,"y":0.2}, ...]`.

### Ngân sách NPU & giới hạn đồng thời
- Chi phí camera = Σ `cost_ms` × fps của **các model khác nhau** mà các chức năng bật trên cam cần (detector dùng chung
  chỉ tính 1 lần). Model crop tính 25% fps (ước lượng), lowfps tính theo `fps` của model.
- Năng lực = `NPU_CAPACITY_MS_PER_S` (mặc định 900 = 3 lõi × ~300 ms/s dùng được; chỉnh trong cài đặt).
- `max_functions` (cài đặt, mặc định 64) = tổng số rule đang bật tối đa.
- **Giấy phép** `MAX_LICENSES` (env, mặc định 16, không sửa trên web): mỗi *loại* chức năng bật trên 1 camera đang chạy = 1 giấy phép (1 camera × 5 chức năng = 5); nhiều vùng cùng loại trên 1 camera dùng chung 1. Vượt → 409 `license_limit` (khi bật/tạo rule và khi bật lại camera). `/runtime/config` chỉ gửi bật tối đa `MAX_LICENSES` cặp (camera, loại) theo id rule nhỏ nhất.
- Tạo/bật rule vượt ngân sách hoặc vượt `max_functions` → API trả **409** kèm chi tiết; web hiện thanh tải.

## 4. API (thêm vào web-demo backend; mọi endpoint dưới `/api/v1`)

Xác thực JWT như cũ. Vai trò `ai-worker` (runner) dùng token máy (sinh lúc cài, trong `aibox.env`).

- `GET /functions/catalog` → `[{type, name, description, requires, params:[{key,label,kind,default,min,max,options}], event_type, available, missing:[capability]}]`
- `GET /functions/budget` → `{capacity_ms, used_ms, max_functions, active_functions, licenses_used, licenses_total, per_camera:[{camera_id, used_ms, licenses}]}`
- `GET /models` → model trong manifest + trạng thái `{id, type, stage, provides, files_present, loaded, cost_ms}`
- `ai_rules` (đã có) → kiểm tra `type` thuộc catalog, model khả dụng, ngân sách (409). Sau thay đổi publish MQTT
  `aibox/config/changed` (giữ cả `config_publisher` cũ).
- `POST /cameras/probe` `{rtsp_url}` → `{ok, codec, width, height, fps, snapshot_base64, error}` (ffprobe/ffmpeg, timeout 8 s)
- Camera create/update/delete → đồng bộ go2rtc (đã có `go2rtc_service`) + publish `aibox/config/changed`.
- Runtime (vai trò ai-worker):
  - `GET /runtime/config` → `{version, cameras:[{id, code, name, rtsp_url (go2rtc local), source_url, is_active, fps}], rules:[{id, camera_id, type, config, is_enabled}], models:[manifest đã lọc khả dụng], employees:[{id, name, code, department, category, embeddings:[[...]]}], plates:[{plate, list, owner}], settings:{snapshot, mqtt}}`
  - `POST /runtime/status` → lưu vào bộ nhớ: `{engine:{decoded_fps, processed_fps, npu_busy, e2e_p50_ms, ...}, cameras:{id:{up, fps}}, models_loaded:[ids], ts}`
  - `GET /runtime/pending-faces` + `POST /runtime/face-embeddings` (runner tính embedding cho ảnh NV khi có model)
- Hệ thống (admin):
  - `GET /system/info` → hostname, version, uptime, cpu %, ram, disk, nhiệt độ, npu (từ runtime status), dịch vụ
  - `GET /system/network`, `PUT /system/network` `{address, prefix, gateway, dns:[...]}` → áp dụng qua
    `sudo /opt/aibox/deploy/sys/aibox-sysctl set-ip …` với **tự quay về sau 120 s** nếu không có
    `POST /system/network/confirm` từ IP mới.
  - `GET/PUT /system/time` (timezone, ntp on/off, ntp server, giờ thủ công)
  - `POST /system/reboot`, `POST /system/restart` (dịch vụ aibox), `GET /system/backup` (JSON cấu hình),
    `POST /system/restore`, `POST /system/factory-reset`
  - `PUT /auth/password` (đổi mật khẩu; lần đăng nhập đầu bắt buộc đổi — cờ `must_change_password` ở user)
- Cài đặt: `GET/PUT /settings/{key}` (bảng `settings(key PK, value JSONB)`): `notify` {telegram:{enabled, bot_token, chat_id}},
  `retention` {days: 30, max_disk_percent: 85}, `npu` {capacity_ms, max_functions}, `device` {name}.
  `POST /settings/notify/test` gửi tin thử.
- Nhân viên: `employees(id, code, name, department, phone, is_active, category staff|vip|blacklist, created_at)`,
  `employee_faces(id, employee_id, image_path, embedding JSONB null, status pending|ok|no_face|no_model)`; CRUD
  `/employees`, upload ảnh `/employees/{id}/faces`.
- Biển số: `plates(id, plate (chuẩn hoá: chữ hoa, bỏ - . khoảng trắng), list white|black, owner, note)`; CRUD `/plates`.
- Sự kiện: giữ `/events` (POST từ runner, list/filter theo `event_type`, camera, thời gian). Sau khi lưu: nếu rule
  `config.notify` và Telegram bật → gửi ảnh + chú thích (nền, không chặn request; chống trùng theo cooldown).
- Dọn dữ liệu: tác vụ nền mỗi 10 phút xoá sự kiện + ảnh cũ hơn `retention.days` hoặc tới khi đĩa < `max_disk_percent`.

## 5. Giao thức engine ⇄ runner (JSON Lines, 1 object/dòng, UTF-8)

**stdin (runner → engine):**
```json
{"cmd":"model","id":"person_det","type":"yolo_det","stage":"frame","files":{"2":"/var/lib/aibox/models/a.cix","8":"..."},"input":{"width":640,"height":384},"classes":["person"],"output":{"format":"yolo11_normboxes_int8"}}
{"cmd":"camera","id":"3","url":"rtsp://127.0.0.1:8554/cam_3","codec":"h264","width":1920,"height":1080,"fps":10,
 "models":["person_det"],"crop_models":[],"lowfps_models":[],"classes":{"person_det":["person"]},"conf":0.25}
{"cmd":"del","id":"3"}
{"cmd":"snap","id":"3","req":"ev-123"}          // ghi khung gần nhất ra /dev/shm/aibox/ev-123.jpg (khung giải mã, mặc định tối đa 1920x1080) rồi trả "snap"
{"cmd":"embed","req":"face-7","path":"/dev/shm/aibox/face-7.jpg","model":"face_emb"}   // ảnh NV -> embedding
{"cmd":"quit"}
```
`camera` còn nhận `crop_interval_s` (tuỳ chọn): model crop chạy tối đa 1 lần / track / S giây (mặc định `--crop-interval` 0.25).
`camera` gửi lại = cập nhật (engine chỉ khởi động lại decode nếu url/codec/size đổi). `conf` = ngưỡng detect thấp nhất
cần cho mọi rule của cam (runner tính). Engine **không** biết polygon/luật.

**stdout (engine → runner):**
```json
{"t":"boxes","cam":"3","ts":1760000000123,"w":1920,"h":1080,"objs":[{"x":0.1,"y":0.2,"w":0.05,"h":0.2,"cls":"person","conf":0.82,"track":17,"held":false}]}
{"t":"attr","cam":"3","track":17,"cls":"person","kind":"face_emb","ts":1760000000123,"model":"face_emb","det_model":"face_det",
 "conf":0.91,"q":0.83,"box":{"x":0.41,"y":0.12,"w":0.03,"h":0.05},"vec":[0.01,...],"jpg":"<base64>"}   // vec 512 chiều, đã chuẩn hoá L2;
 // jpg = ảnh crop đầu (JPEG <= 480 px) của chính khuôn mặt này: ảnh sự kiện khuôn mặt (snapshot chụp trễ tới ~2 s)
{"t":"attr","cam":"3","track":17,"cls":"person","kind":"face_det","ts":...,"model":"face_det","conf":0.91,"q":0.83,"box":{...}}  // chỉ có face_det
{"t":"embed","req":"face-7","ok":true,"vec":[...],"model":"face_emb","conf":0.88,"q":0.9,"box":{...}}   // hoặc {"ok":false,"error":"no_face"}
{"t":"attr","cam":"7","track":4,"kind":"plate","text":"30A12345","conf":0.93}
{"t":"snap","req":"ev-123","path":"/dev/shm/aibox/ev-123.jpg","ok":true}
{"t":"camstate","cam":"3","up":true,"restarts":0}
{"t":"models","loaded":["person_det"],"failed":{"vehicle_det":"file not found"}}
{"t":"stat","decoded_fps":320.1,"processed_fps":318.0,"npu_busy":0.86,"frames_per_call":5.2,"e2e_p50_ms":37,"e2e_p95_ms":58,"cpu":0.57,"mem_avail_mb":1200,"per_cam":{"3":{"proc":10,"dec":10}}}
{"t":"log","level":"warn","msg":"..."}
```
Toạ độ chuẩn hoá theo khung nguồn. `track` duy nhất theo camera **và lớp**. `held=true`: track bị lỡ frame, box là dự đoán
Kalman (runner không dùng held để tạo sự kiện). Engine phát `boxes` cho mọi frame đã xử lý (kể cả rỗng).

### 5.1 Chuỗi crop khuôn mặt (engine)
- Với mỗi track `person` đang hiển thị, không held, của camera có `face_det` trong `crop_models`, tối đa 1 lần /
  `crop_interval_s`: cắt vùng đầu + thân trên (55 % trên của box, thêm 5 % phía trên, rộng thêm 15 %) từ khung đã giải mã
  (bỏ qua nếu box cao < `--crop-min-person-px` 48 px) → hàng đợi chung mọi camera của model `face_det`.
- Batching: chạy batch lớn nhất (B8) khi đủ, hoặc khi crop cũ nhất đã chờ `--crop-batch-wait-ms` (30); khi đó chọn graph
  có thông lượng tốt nhất theo thời gian NPU đo được (vd. 1–3 crop → B1, nhiều hơn → B8 có đệm). Hàng đợi > `--crop-queue`
  (64) → bỏ crop cũ nhất (`stat.crop_dropped`). Batch crop chỉ chạy khi **không** có batch detector nào chờ, và chỉ khi
  phần NPU của crop (trung bình ~1 s) < max(`--crop-npu-share` 0.3, 0.9 − phần của detector) → frame luôn được ưu tiên.
- `face_det` (`yolov8_face_p1`): input NHWC RGB 320x320 letterbox giữa, viền đen, giá trị thực = pixel/255 (lượng tử hoá
  theo descriptor: `q = round(x·scale − zp)`; graph B1 có scale 258.8 ≠ 255 nên engine dùng LUT). Output [B,20,A]: x1,y1,x2,y2
  (0..1), score, 5×(kx,ky,kvis); giải lượng tử `(q+zp)/scale`. Lấy mặt ≥ `--face-conf` 0.5, NMS 0.4, bỏ mặt hẹp hơn
  `--face-min-px` 20 px; chọn mặt điểm cao nhất ưu tiên ở giữa box người (ảnh NV: mặt lớn nhất).
- `q` (0..1) = min(1, score/0.8) × min(1, rộng/64 px) × chính diện (yaw: mũi/miệng so với giữa hai mắt; pitch: mũi giữa
  mắt và miệng; không phụ thuộc roll). Mặt nghiêng ~0, chính diện ≥ 64 px ~1. Runner lọc bằng `min_quality`.
- Căn chỉnh: biến đổi đồng dạng (Umeyama) 5 điểm → mẫu ArcFace 112x112 (như face-engine), warp song tuyến, viền đen.
- `embedding` (ArcFace w600k_r50): input NCHW RGB `(pixel − 127.5)/127.5` (`input.mean/std/layout` đổi được), lượng tử hoá
  theo descriptor (int16/int8/uint8/f32); output dim (mặc định từ graph) → giải lượng tử → chuẩn hoá L2 → attr `face_emb`.
  Không có model embedding nào `after: face_det` trên camera → attr `face_det` (box + q, không vec).
- `embed`: ảnh (JPEG qua libjpeg + xoay theo EXIF; PNG/WebP… qua ffmpeg), thu về ≤ 1280 px, letterbox cả ảnh vào face_det,
  mặt lớn nhất → căn → embedding (model `after` của nó, hoặc face_det đầu tiên). Lỗi: `no_face`, `no face detector`,
  `model not loaded: …`, `file not found: …`, lỗi giải mã ảnh. Trả lời bất đồng bộ (luồng crop).
- `stat` thêm: `crop_runs_s` (crop đưa vào/s), `crop_dropped` (cộng dồn), `crop_npu_busy` (0..1, đã gồm trong
  `npu_busy`), `crop: {model: {calls, items, out, dropped, queue}}` (cộng dồn từ lúc nạp; `out` = số mặt / số vector).

### 5.2 Model CPU & thuộc tính xe (engine, 2026-10-28)
- Manifest `runtime: cpu` (mặc định `npu`; chỉ cho model `stage: crop`): engine nạp file `.onnx` (mục batch 1) bằng
  ONNX Runtime 1.22, CPU EP thường (không NPU EP), **một session + một luồng worker riêng** mỗi model, hàng đợi có giới
  hạn `--cpu-queue` 16 (đầy: bỏ retry cũ nhất trước, rồi crop cũ nhất; không bao giờ chặn luồng frame/NPU). Số luồng
  intra-op: `threads` trong manifest, mặc định `--cpu-threads` 1 (pi6 car_attr_240: 86 ms/crop, 2 luồng 59 ms; ~135 MB
  RSS). Lỗi nạp (thiếu file, input/output sai, engine build không có ONNX Runtime → `cpu runtime unavailable`) báo trong
  `models.failed` như model NPU. Core chuyển `runtime` / `threads` sang lệnh `model`.
- `vehicle_attr` (car_attribute_v1 của pi5, brand 30 / color 7 / seat 6; NPU hoặc CPU) chạy **một lần mỗi track xe**
  (`attr_gate.hpp`): box đạt chuẩn = phát hiện thật (không held), cạnh ngắn ≥ `--vehicle-attr-min-px` 96, conf ≥ 0.5,
  cách mép khung 0,5 %, dài/ngắn ≤ 2,5. Box đạt chuẩn đầu tiên mở cửa sổ `--vehicle-attr-window` 0,5 s; giữ box tốt
  nhất (điểm = conf × diện tích, như ảnh track của core) dưới dạng crop đã thu về 240x240 (xe + 5 % mỗi phía, kéo giãn,
  không letterbox) rồi gửi một lần. Retry tối đa 1: kết quả conf < 0,6 và box sau lớn ≥ 1,3× và muộn ≥ 1 s. Track kết
  thúc (không thấy 2 s) mà chưa đạt chuẩn → gửi box tốt nhất nếu cạnh ngắn ≥ 64 px. Trạng thái xoá 30 s sau lần thấy
  cuối; crop giữ toàn engine ≤ `--vehicle-attr-held` 64 (fallback ≤ 32). **Không phụ thuộc biển số**: `skip_crop` /
  `crop_only` chỉ áp dụng cho crop mặt / biển số, mọi track xe của camera có `vehicle_attr` đều được nhận dạng.
- attr `vehicle_attr` giữ nguyên định dạng (`brand`, `color`, `seat` + `_conf`, `conf` = min của 3). `stat.crop` của
  model CPU: `{calls, items, out, dropped, queue, avg_ms, errors, runtime:"cpu"}`; `stat.mem`: `cpu_q`, `attr_held`.

## 6. Luật trong runner (`runner/aibox_runner/rules/`)

Mỗi luật là một class nhận `on_frame(cam, ts, objs)` và `on_attr(...)`, trả danh sách `Event(rule_id, type, track,
conf, box, details)`; dùng chung: `in_polygon(foot_point)`, `crossed(line, prev, cur)`, cooldown theo (rule, track) và
theo rule, schedule. Sự kiện → runner gửi `snap` cho engine → vẽ bbox/polygon lên JPEG → `POST /events`:
```json
{"source_event_id":"r12-cam3-t17-1760000000123","camera_code":"c3","ai_rule_id":12,"event_type":"intrusion","severity":"warning",
 "occurred_at":"2026-10-15T03:00:00.123Z","image_base64":"...",
 "details":{"title":"Xâm nhập vùng cấm","track_id":17,"class":"person","confidence":0.82,"bbox":{...},"extra":{}}}
```
Spool đĩa khi API lỗi (giữ cơ chế `events.py` cũ). Sự kiện khuôn mặt (face/attendance/unauthorized) kèm thêm ảnh cắt
đầu–vai của bbox người: `media:[{content_base64, media_type:"crop", label:"face_crop"}]`.

Luật dùng chung phiếu khuôn mặt (`FaceVoting`): mỗi `attr` `face_emb` (engine, mỗi ~0,25 s / track người) bỏ phiếu cho nhân
viên giống nhất (cosine ≥ similarity) hoặc "người lạ"; sau `min_votes` (3) phiếu, đa số quyết định (cửa sổ 15 phiếu).
- `face_attendance`: nhân viên `staff` được nhận diện (trong vùng) → bản ghi điểm danh của (nhân viên, ngày địa phương):
  lần đầu thấy = giờ vào (camera mode check_in/both), lần cuối thấy = giờ ra (check_out/both; cập nhật mỗi 5 s khi còn
  thấy), mỗi track +1 lượt nhận diện. Lần điểm danh vào đầu tiên trong ngày → sự kiện `attendance` (ảnh + face crop;
  ảnh này thành ảnh của bản ghi). Runner giữ bản ghi **tích luỹ** (`<spool>/attendance/state.json`) và gửi các bản ghi
  thay đổi mỗi 15 s: `POST /runtime/attendance {items:[{employee_id, date, first_seen, last_seen, first_camera_id,
  last_camera_id, first_event_id, counts:{camera_id:n}, rule_id}]}` — API gộp idempotent (first = sớm nhất, last = muộn
  nhất, đếm theo camera = max), API lỗi thì giữ lại gửi sau.
- `unauthorized_person`: người trong vùng → 1 sự kiện/track khi: người lạ, danh sách đen, người đã đăng ký không thuộc
  `allowed_employees`/`allowed_departments`, hoặc (alert_unknown) chưa nhận diện được sau `unknown_timeout_s` từ lúc vào
  vùng. `extra.reason` = stranger | blacklist | not_allowed | unknown.
- `staff_absent`: số người trong vùng < min_people liên tục absent_s (trong lịch) → 1 sự kiện/lần vắng; có đủ người liên
  tục present_s → hết vắng, `report_return` → sự kiện info `extra.status="returned"`, `absent_s` = thời gian vắng.
- `line_cross` đếm theo lớp: mỗi lượt vượt ghi thêm vào `by_class`; `wrong_way` chỉ báo chiều ngược (`extra.wrong_way`).

Engine không cần phát gì thêm cho các luật mới ngoài `boxes` (lớp person/bicycle/car/motorbike/bus/truck, track theo lớp)
và `attr` kind `face_emb` (`track` = track người, `cls` "person" hoặc bỏ trống, `vec`, `q` tuỳ chọn).

MQTT bbox (giữ dạng web-demo LiveView, topic `aibox/camera/<camera_id>/metadata`): `{"camera_id", "timestamp",
"bounding_boxes":[{x,y,w,h,label,confidence,class_id,color}], "polygons":[...vùng của rule đang bật để web vẽ...],
"texts":[], "labels":[...], "alert":bool}`. Nhãn: `"person 17"`, `"Nguyễn Văn A"`, `"30A-123.45"`. Màu đỏ khi track đang
vi phạm một luật.

## 7. Kiểm thử không cần pi6
- Engine: build trên WSL/x86 với `-DAIBOX_FAKE_NPU=ON` (stub NOE: trả box giả) để kiểm tra giao thức + decode CPU.
- Runner: `pytest runner/tests` (luật với track giả), `python -m aibox_runner --fake-engine tools/fake_engine.py`.
- API: `pytest api/tests` trên SQLite? Không — model dùng JSONB/UUID Postgres → test với Postgres trong docker WSL.
- Web: `npm run build` + chạy với API local.

## 8. Phần "vận hành" (v0.2) — hợp đồng bổ sung

### 8.1 Sự kiện
- Bảng `events` thêm cột: `status` (`new` | `acknowledged` | `resolved` | `false_alarm`, mặc định `new`),
  `handled_by` (username), `handled_at`, `note` (text). Startup migration `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`.
- `PATCH /events/{id}` `{status?, note?}` (operator+) ; `POST /events/bulk` `{ids:[...], action:"ack"|"resolve"|"false_alarm"|"delete"}`
  (delete: admin) ; `GET /events/export.csv?<cùng bộ lọc list>` (UTF-8 BOM, cột: thời gian, loại, camera, mức độ, nội dung,
  độ tin cậy, trạng thái, người xử lý, ghi chú, link ảnh) ; list/count nhận thêm `status=`.
- `GET /events/unread-count` → `{count}` (status=new, 24 h gần nhất).
- **Clip video**: sau khi lưu sự kiện, API (tác vụ nền, tối đa 2 clip song song, bỏ qua nếu đang bận) chạy
  `ffmpeg -rtsp_transport tcp -i rtsp://127.0.0.1:8554/restream/<code> -t <clip_seconds> -c copy -movflags +faststart <storage>/events/<id>/clip.mp4`
  rồi thêm `event_media` label `clip` (mime video/mp4). Cài đặt `settings.clips` `{enabled: true, seconds: 10}`.
  Clip là đoạn **sau** thời điểm sự kiện (box không giữ bộ đệm trước).
- **Thông báo tức thời**: sau khi lưu, API publish MQTT `aibox/events` (retain=false) payload
  `{id, event_type, title, camera_id, camera_name, severity, occurred_at, thumbnail_url}`. ACL: anonymous đọc được
  `aibox/events` (trình duyệt). Web: chuông có số chưa xử lý, popup góc màn hình, âm thanh tuỳ chọn (lưu localStorage).

### 8.2 Thống kê đếm
- Bảng `counter_stats(id, rule_id, camera_id, bucket_start timestamptz (phút), in_count int, out_count int,
  max_count int, avg_count float, samples int)`, unique (rule_id, bucket_start).
- Runner gửi mỗi 60 s: `POST /runtime/counters` `{items:[{rule_id, camera_id, bucket_start (ISO, đầu phút),
  in_count, out_count, max_count, avg_count, samples}]}` cho rule `line_cross` (in = A→B, out = B→A, đếm **mọi** lượt
  vượt, không phụ thuộc cooldown) và `crowd_count` (max/avg số người trong vùng mỗi phút). Upsert cộng dồn.
  line_cross gửi thêm `by_class: {lớp: {in, out}}` → bảng `counter_class_stats(rule_id, camera_id, bucket_start, cls,
  in_count, out_count)` unique (rule_id, bucket_start, cls), cộng dồn.
- `GET /reports/counters/classes?rule_id=&camera_id=&from=&to=&interval=` → `[{bucket, cls, label, in, out}]`;
  `GET /reports/export.csv?kind=classes` (Thời gian, Loại đối tượng, Vào, Ra).
- `GET /reports/counters?rule_id=&camera_id=&from=&to=&interval=hour|day` → `[{bucket, in, out, max, avg}]`.
- `GET /reports/events?from=&to=&interval=hour|day&group=type|camera` → `[{bucket, key, count}]`.
- `GET /reports/export.csv?kind=counters|events&...`.

### 8.3 Camera
- `POST /cameras/discover` `{timeout_s: 4}` → ONVIF WS-Discovery (UDP multicast 239.255.255.250:3702, Probe
  NetworkVideoTransmitter) trên mọi interface → `[{ip, xaddrs, manufacturer?, model?, name?}]` (không cần đăng nhập camera).
- `GET /cameras/templates` → mẫu RTSP theo hãng: `[{brand, label, main, sub}]` với placeholder `{user} {pass} {ip} {port} {channel}`
  (Hikvision, HiLook, Dahua, KBVision, Imou, EZVIZ, Uniview, Tiandy, Vantech, Generic ONVIF).
- `GET /cameras/{id}/snapshot.jpg` → khung hình hiện tại (go2rtc frame.jpeg, cache 5 s) để làm ảnh thu nhỏ.

### 8.4 Người dùng & nhật ký
- Vai trò: `admin` (tất cả), `operator` (xem + xử lý sự kiện + bật/tắt chức năng, không sửa hệ thống/người dùng),
  `viewer` (chỉ xem), `ai-worker` (runner). `GET/POST/PUT/DELETE /users` (admin; không xoá chính mình / admin cuối cùng),
  `POST /users/{id}/reset-password`.
- Bảng `audit_logs(id, ts, username, action, target, detail JSONB, ip)`; ghi cho: đăng nhập (thành công/thất bại),
  CRUD camera/chức năng/người dùng/nhân viên/biển số, cài đặt, mạng, giờ, khởi động lại, khôi phục, xử lý sự kiện.
  `GET /audit-logs?from&to&username&action&limit&offset` (admin).

### 8.5 Hệ thống
- `GET /system/logs?service=api|runner|engine|go2rtc|nginx&lines=200` (admin) → `{lines:[...]}` qua
  `aibox-sysctl logs <service> <n>` (journalctl, đã lọc service hợp lệ).
- Cập nhật phần mềm: `POST /system/update` (multipart `.tar.gz` tạo bởi `deploy/make-update.sh`, có `VERSION` +
  `sha256sums`) → lưu `/var/lib/aibox/updates/`, kiểm tra checksum → `aibox-sysctl update <file>` (giải nén vào thư mục
  tạm, chạy `deploy/install.sh --skip-apt`, nếu dịch vụ không lên trong 60 s thì khôi phục bản cũ từ `/opt/aibox.prev`).
  `GET /system/version` → `{version, build, updated_at}`.
- Tích hợp: `settings.integrations` `{webhook: {enabled, url, secret}, mqtt: {enabled, host, port, username, password,
  topic_prefix, tls}}`. Sau khi lưu sự kiện: webhook POST JSON (HMAC-SHA256 header `X-AIBox-Signature` nếu có secret,
  timeout 5 s, thử lại 3 lần) ; MQTT ngoài: publish `<prefix>/events`. `POST /settings/integrations/test`.
- Trình hướng dẫn lần đầu: `settings.setup` `{completed: bool}`; web hiện wizard (đổi mật khẩu → tên box + múi giờ →
  mạng → thêm camera (quét ONVIF) → bật chức năng) khi `completed=false`, có nút bỏ qua.

### 8.6 Điểm danh khuôn mặt (v0.5)
- Bảng `attendance(id, employee_id FK employees ON DELETE CASCADE, date (ngày theo giờ box), first_seen, last_seen,
  first_camera_id, last_camera_id, first_snapshot (object key: face crop của sự kiện điểm danh vào), first_event_id
  (source_event_id), counts JSONB {camera_id: n}, count, rule_id)`, unique (employee_id, date). Dọn theo
  `COUNTER_RETENTION_DAYS`.
- `POST /runtime/attendance` (ai-worker/admin) — xem §6; ảnh được gắn khi sự kiện `attendance` có
  `source_event_id = first_event_id` tới (trước hay sau bản ghi đều được).
- `GET /attendance?from=&to=&employee_id=&department=&camera_id=&q=&page=&per_page=` (mặc định hôm nay) →
  `{total, page, per_page, from, to, items:[{id, date, employee_id, employee_code, employee_name, department, category,
  first_seen, last_seen, first_camera_id/_name, last_camera_id/_name, count, worked_s, snapshot_url}]}`.
- `GET /attendance/summary?from=&to=&department=` → `{total_staff, departments, days:[{date, present, absent, total}]}`.
- `GET /attendance/export.csv?<bộ lọc như list>` (media token như CSV sự kiện).
- `GET /employees?category=&department=`, `GET /employees/departments` (cho tham số `departments`).
- Web: trang **Điểm danh** (`/attendance`, nhóm GIÁM SÁT), cột Phân loại + lọc ở Danh sách nhận diện → Nhân viên,
  biểu đồ "Lượt qua line theo loại" ở Thống kê.
