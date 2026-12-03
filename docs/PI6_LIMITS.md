# pi6 (Orange Pi 6 Plus, CIX P1) — giới hạn khi chạy

Tổng hợp mọi số đo trên box thật (2026-10-21 → 2026-11-17). Số trong bảng là **đo thật** trừ chỗ ghi "ước tính".
Camera 1080p H.264 15 fps nếu không ghi khác. Chi tiết VPU: [VPU_DIRECT.md](VPU_DIRECT.md).

## 1. Phần cứng và trần của từng khối

| Khối | Trần | Ghi chú |
|---|---|---|
| CPU | 12 nhân | Không bao giờ là nút cổ chai (17–33 % ở 16–32 cam). Governor performance không đổi kết quả. |
| RAM | 7.4 GB, **không swap** | Nút cổ chai khi > 30 cam. Dưới ~600 MB trống là nguy hiểm (box từng treo cứng khi hết RAM). |
| NPU (Zhouyi) | ngân sách `capacity_ms` 1300–1350 ms/s | Nút cổ chai cho biển số / khuôn mặt. Giữ ≤ 85–90 % để không rớt khung. |
| VPU giải mã | ~760–950 khung 1080p/s (4 nhân gộp, ~1.05–1.3 ms/khung) | Trần phần cứng. 2K HEVC tốn hơn 1080p tỉ lệ theo số điểm ảnh. |
| VPU mã hoá | ~510 khung 1080p/s (1.97 ms), ~975 khung 720p/s | Chỉ dùng khi `AIBOX_LIVE_OUTPUT=stream`. Dùng chung VPU với giải mã. |
| Ổ đĩa | thẻ microSD sau đầu đọc USB 2 | fsync có lúc treo 1.8–21 s. Lâu dài nên chuyển eMMC / NVMe. |

VPU giải mã và mã hoá chung một ngân sách khoảng 1000 ms VPU mỗi giây: 1080p giải mã ≈ 1.05–1.3 ms, mã hoá
1080p ≈ 2 ms, 720p ≈ 1 ms mỗi khung.

## 2. Số camera theo cách chạy

### 2.1 Chỉ AI, không stream video ra (`AIBOX_LIVE_OUTPUT=mqtt`)

| Chức năng (15 fps) | Số cam | Tải đo được | Giới hạn bởi |
|---|---|---|---|
| Phát hiện xe (`vehicle_det`) | **40** | NPU 92 %, RAM trống 1.4 GB, p95 34 ms | NPU |
| Phát hiện xe, LiveView MQTT, không sự kiện | 32 | NPU 70 %, RAM trống ~1.6 GB, 14.5–15.1 fps | — (đã đủ) |
| Nhận diện biển số (đủ luồng) | **25** khuyến nghị | 20 cam: NPU 85 %, 2.9 GB · 25 cam: NPU 89 %, 2.4 GB · 28 cam: NPU 91 %, 2.1 GB | NPU + RAM |
| Biển số 30 cam | không nên | NPU 93 %, RAM dao động còn < 600 MB (2/4 lần thử) | RAM |
| Khuôn mặt 2K HEVC, AI **20 fps**, LiveView MQTT (2026-11-17) | **20** khuyến nghị | 20 cam: 19.5–19.8 fps, NPU 72 %, RAM trống ≥ 1.3 GB, 0 rớt · 22 cam: NPU 76 %, RAM còn 0.9 GB · 24 cam: RAM tụt 446 MB → chốt an toàn tự hạ về 16 | RAM (~215 MB / cam 2K) |
| Khuôn mặt 2K HEVC 25 fps nguồn, AI 15 fps (2026-10-22) | 16 | NPU 47–54 %, 0 rớt, RAM trống 1.4 GB | (chưa thử > 16 lúc đó) |
| Hỗn hợp 2 khuôn mặt + 14 biển số | 16 | NPU ~70 %, ~305 fps | — |
| Hỗn hợp 4 khuôn mặt + 12 biển số | 16 | NPU p95 75 % | — |

Biển số: lần đọc đầu không bao giờ rớt; khi quá tải chỉ các lần đọc lại bị bỏ.

### 2.2 AI + stream video có vẽ khung ra (`AIBOX_LIVE_OUTPUT=stream`)

Engine với lớp VPU trực tiếp (mvx.cpp), AI 15 fps, phát hiện xe:

| Cấu hình | Giải mã (AI) | Stream ra | RAM trống |
|---|---|---|---|
| 16 cam, stream 1080p 15 fps | 14.7–15.0 fps | 13.0–13.3 fps | 3.1 GB |
| 16 cam, stream 1080p 10 fps | 14.8 fps | 10.0 fps (không rớt) | 3.1 GB |
| 20 cam, stream 1080p | 14.8–14.9 fps | 12.5 fps | 2.9 GB |
| 20 cam, stream 720p | 14.6–15.0 fps | 13.8 fps | — |
| 32 cam, stream 540p | 13.6–13.7 fps | 12.6 fps (NPU 84 %) | 2.1 GB |

AI 20 fps + stream 10 fps (đo bằng mvxbench, camera thật chỉ phát 15 fps):

| Stream ra | Số cam giữ đủ 20 fps |
|---|---|
| 1080p | 14 |
| 720p | 20 |
| 540p | 22 |

Khi VPU quá tải thì **giải mã (AI) tụt trước**, stream vẫn giữ nhịp. Đừng hạ `AIBOX_OSD_FPS` khi nhiều cam: hạ fps stream
làm giải mã tụt theo (≈ fps stream + 1.5).

### 2.3 Tóm tắt nhanh

| Muốn | Tối đa |
|---|---|
| 16 cam 1080p vào + 1080p ra, đủ 15 / 15 fps | **không đạt** (stream ~13 fps) |
| 16 cam AI 15 fps + stream 1080p 10 fps | đạt |
| 20 cam AI + stream 720p | đạt |
| Chỉ AI phát hiện xe | 40 cam |
| Chỉ AI biển số | 25 cam |
| Chỉ AI khuôn mặt 2K, 20 fps, MQTT | 20 cam (22 chạy được nhưng RAM sát) |

## 3. Chi phí NPU từng model (đo trong engine)

| Model | ms / khung | Dùng cho |
|---|---|---|
| `vehicle_det` (YOLO11s 640×384) | 7.7 | xe, biển số (≈ 0.19 % NPU mỗi khung/giây) |
| `plate_det` / `plate_ocr` | 3.4 / 1.2 (mỗi biển) | biển số |
| `head_det` | 2.1 | khuôn mặt |
| `face_det` / `face_emb` (ArcFace) | 0.95 / 7.2 (mỗi mặt) | khuôn mặt |
| `coco6` (người) | 2.15 | người, vùng cấm, đếm |
| `fire_smoke` | 5.2 | lửa / khói |

Bộ nhớ NPU chỉ vừa cả 8 model khi không dùng `fire_smoke` b1 và `face_emb` b8 (còn dư khoảng một graph 3.5 MB).

## 4. RAM

- Engine giải mã NV12: 16 cam ≈ 1.75 GB, 40 cam ≈ 4.26 GB (1080p).
- Cam 2K HEVC tốn ~215 MB / cam tổng cộng (engine 2.15 GB ở 16 cam, mỗi cam thêm một ffmpeg kéo RTSP ~54 MB, bộ đệm
  VPU 2K không hiện trong RSS) → giới hạn khuôn mặt 2K là RAM chứ không phải NPU.
- Vùng đệm khung hình mỗi cam: mặc định 8 khung (box đang dùng 6 khung, `--pool-mb 18.5` trong
  `/opt/aibox/bin/aibox-engine-pool6`). Vùng đệm **phình lên khi khởi động nhiều cam cùng lúc và không co lại**
  (sáng 2026-11-17: 94 khung, 1.17 GB; RAM trống 2.3 GB thay vì 3.1 GB). Khởi động lại aibox-core là về mức thường.
- CMA giữ `cma=640M`: driver chỉ dùng 10–13 MB; tăng CMA làm tệ hơn, giảm xuống 256M từng gây sự cố.
- Không build / compile trên box khi đang chạy camera (cc1plus 0.6–0.9 GB đã từng làm treo box).

## 5. Đã thử, không tăng được nữa

| Thử | Kết quả |
|---|---|
| Vá driver VPU cho mỗi job 1–2 nhân, chạy song song (2026-11-17) | Nhân chạy song song thật nhưng tổng không tăng; 4 nhân / job của CIX là tốt nhất |
| Khoá tần số VPU 1.2 GHz | Không đổi (VPU tự lên 1.2 GHz khi tải nặng) |
| `hw_ncores` 2 / 1 | Chậm đi gần tuyến tính |
| Cùng mức ưu tiên giải mã / mã hoá | Trong engine tụt còn 11 / 11 fps → giữ 1 / 3 |
| Gộp nhiều khung mỗi job encoder | Stream đủ nhưng giải mã tụt 6–9 fps |
| Ưu tiên 0 (preemption) cho decoder | Giải mã đủ 15 fps nhưng encoder gần như đói |
| CPU governor performance | Không đổi |

Hướng còn lại (người dùng quyết định không làm stream theo yêu cầu, 2026-11-17): chỉ mã hoá camera đang có người xem;
giới hạn vùng đệm khung hình.

## 6. Lưu ý vận hành

- **Sau khi rút điện cắm lại phải bấm nút nguồn**: box không tự bật.
- Engine phải là bản có `find_node` (2026-11-17): số `/dev/videoN` của VPU đổi giữa các lần khởi động; bản cũ mở nhầm
  thiết bị, rơi về libavcodec, ~2.7 fps / cam.
- Module VPU `amvx` chỉ nạp lại được **một lần mỗi lần khởi động** (driver không gỡ sạch miền nguồn); lần hai mất VPU
  tới khi khởi động lại.
- **Không đọc** `/sys/kernel/debug/clk/clk_summary`: khoá clock của kernel bị deadlock, phải khởi động lại.
- **Không dùng** `RuntimeWatchdogSec` của systemd trên CIX P1 (watchdog phần cứng reset ngẫu nhiên); dùng `aibox-wdog`.
- Không chạy thử dma-buf trên NPU khi box đang phục vụ (từng làm NPU kẹt ~7 phút).
- Log: đã chặn rsync `/var/log` lúc 00:00 (từng gây treo IO 10–21 s, rớt ~47k khung).

## 7. Cấu hình box hiện tại (2026-11-17)

Đang thử tải khuôn mặt: 20 cam `face-sim-*` (nguồn clip 2K trong `/var/lib/aibox/sim`, luồng go2rtc `facesim_*`),
`AIBOX_LIVE_OUTPUT=mqtt`; 17 cam cũ tạm tắt (danh sách `~/facesim/active_ids.txt`). Trả lại cấu hình bên dưới bằng
`~/facesim/facebench.sh restore` (chạy bằng root). Cấu hình trước khi thử:

- 16 cam đang bật (`dup-12..dup-27` tắt), phát hiện xe 15 fps, `events: false`.
- `AIBOX_LIVE_OUTPUT=stream`, `AIBOX_OSD_FPS=15`, `AIBOX_OSD_HEIGHT=1080`, `MAX_CAMERAS` / `MAX_LICENSES` 40,
  `AIBOX_ENGINE_BIN=/opt/aibox/bin/aibox-engine-pool6`.
- Đo được: 16 / 16 cam, giải mã ~14.8 fps, NPU ~44 %, nhiệt độ 43–47 °C.
- Module VPU: bản vá đang nạp ở chế độ `session_ncores=0` (y như gốc); khởi động lại sẽ về module gốc.
