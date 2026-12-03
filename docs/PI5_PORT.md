# Bản Orange Pi 5 (RK3588)

Port từ bản Orange Pi 6 v0.7.7 (repo `box-ai-pi6`, tham chiếu, không sửa). Luồng xử lý, protocol engine↔runner,
runner, API, web và luật nghiệp vụ **giữ nguyên**. Chỉ tầng phần cứng thay đổi.

## Khác biệt pi6 → pi5

| Phần | pi6 (CIX P1) | pi5 (RK3588) | File |
|---|---|---|---|
| NPU | Zhouyi, NOE, `.cix`, batch 1–8 | RKNN 2.3.2, `.rknn` batch 1, **3 core**: mỗi graph có 3 context (`rknn_dup_context`), slot k chạy trên core k | `engine/src/npu.{hpp,cpp}` |
| Lượng tử output | `real = (q + zp) / scale` | RKNN `real = (q - zp) * scale`, được đổi sang quy ước NOE (`scale' = 1/scale`, `zp' = -zp`), nên decoder giữ nguyên | `npu.cpp` |
| Input | ONNX NHWC [0,1], NOE lượng tử | byte RGB thô u8 NHWC; mean/std nằm trong graph (`raw_pixels`, LUT đồng nhất) | `npu.cpp`, `models/face.cpp` |
| Giải mã video | `*_v4l2m2m`, VPU xuất RGB24 + DSL, rộng phải chia hết cho 64 | `*_rkmpp` → DRM PRIME NV12 → RGA3 đổi màu + scale vào frame pool; không giới hạn độ rộng | `engine/src/vdec.cpp`, `camera.cpp` |
| Tải NPU (`npu_busy`) | thời gian NPU bận / thời gian thực | thời gian bận của các core / (3 × thời gian thực) | `scheduler.cpp` |
| Crop model | luôn slot 0 | slot của luồng NPU đang chạy (trải ra 3 core) | `scheduler.cpp` |
| Ngân sách NPU | `NPU_CAPACITY_MS_PER_S` 900 | 2700 (3 × 900; `cost_ms` tính theo 1 core) | `api/app/core/config.py`, `models/manifest.yaml` |
| ArcFace | INT16 | FP16 (INT8 chỉ đạt cosine 0.954) | `models/build-rknn` |
| OS | Ubuntu 24.04 Orange Pi, NetworkManager | Ubuntu 22.04 Rockchip (Joshua-Riek), Python 3.10, PG 14; netplan → NetworkManager bằng `deploy/sys/migrate-to-nm.sh` | `deploy/` |
| Thư viện | `/usr/share/cix`, libav CIX | `librknnrt`, `librga-dev`, `libav*-dev` (PPA rockchip-multimedia) | `engine/CMakeLists.txt`, `install.sh` |
| User / host | `orangepi`, `pi6` | `ubuntu`, `pi5` (192.168.1.179) | `push-to-box.sh` |

## Cài đặt trên pi5 mới

```bash
# trên PC
deploy/push-to-box.sh pi5
# trên box
cd ~/aibox-src
sudo ./deploy/sys/migrate-to-nm.sh          # một lần; sau đó, từ một phiên SSH MỚI:
sudo ./deploy/sys/migrate-to-nm.sh confirm   # nếu không confirm, sau 5 phút tự quay về cấu hình mạng cũ
sudo ./deploy/install.sh --models ~/aibox-models   # thư mục *.rknn (models/build-rknn)
```

## Kết quả đo (2026-10-19)

| Hạng mục | pi5 | pi6 |
|---|---|---|
| Biển số, `traffic_4min.mp4` 1080p | 18/24 xe có track đọc đúng (**75 %**), ký tự 93.4 % | 74 %, 92 % |
| Lửa, giây khớp FP32 | **136/139**, 1 giây báo thừa | 97 % |
| Khói, giây khớp FP32 | 25/33 (76 %) | 94 % |
| ArcFace trong engine vs FP32 (ảnh đã căn) | cosine **1.0000** | 0.9994 (INT16) |
| face_det điểm mốc vs FP32 | trung vị 0.75 px, p90 1.06 px | ~1.0 px |
| 16 camera lửa/khói, 2 fps | NPU 28 %, e2e p95 68 ms | 17.8 % |

Thời gian 1 lần chạy trên 1 core NPU (b1, rknnlite, gồm I/O Python):

| Model | ms |
|---|---|
| coco6 | 17 |
| face_det | 7.3 |
| ArcFace FP16 | 22 |
| plate | 18 |
| digit | 3.7 |
| lửa/khói | 25 |

## Còn lại

- **Benchmark tải 16 license** (face / biển số / hỗn hợp, FullHD 15 fps). Đã có `mixbench.py` và clip test. Chưa có số
  hợp lệ: phiên 2026-10-19 bị dừng theo yêu cầu, và lúc đó trên pi5 có một chương trình khác cũng đang dùng NPU
  (python kéo RTSP từ 192.168.1.198). Phải đo lại khi pi5 rảnh, rồi đặt lại `cost_ms` cho từng model, ngân sách và
  mức tự hạ fps.
- **Face ChokePoint** (độ chính xác nhận diện end-to-end). Dữ liệu đã chuẩn bị bị mất, phải tải lại ~1 GB và cần duyệt.
- **Khói**: hiệu chuẩn thêm video khói thật để vượt mức 76 %. Lượng tử lai FP16 đã thử, không đạt
  (`models/build-rknn/README.md`).
- **Unit test** API / runner / engine-fake trên Python 3.10. Tất cả Python dùng cú pháp 3.10, nhưng chưa chạy lại
  sau khi port.

## Cập nhật 2026-11-23: merge pi6 mới nhất (4d12da4) + chạy tải nặng

Branch `merge-pi6-4d12da4`. Đã merge toàn bộ pi6 từ v0.7.8 đến 4d12da4 (aiboxd Go, aibox-core C++, web mới, Nx,
credit, thuộc tính xe) và giữ tầng RK3588. Stack cài trên pi5 bằng `deploy/install-next.sh`; stack Python cũ
vẫn còn, tắt; `aibox-stack python` để quay lại.

### Đo trên RK3588 (micro-bench, 3 core, NPU ~90 %)

Batch > 1 chỉ tăng 0–5 % và không gắn được 1 core (RKNN chuyển về AUTO). Thêm **context thứ 2 mỗi core** thì tăng
25–45 %, vì phần CPU (input/output) chạy chồng lên lúc NPU tính.

| Model | b1, 1 ctx/core | b1, 2 ctx/core | b4 / b8 |
|---|---|---|---|
| veh_320 (ảnh/s) | 283 | 351 | 352 / 365 |
| yolo11s_320 người | 244 | 314 | 315 / 330 |
| kpt_plate_320 | 375 | 542 | 522 / 557 |
| digit_256 INT8 | 573 | 876 | 857 / 882 |
| car_attr FP16 | 91 | 110 | 127 / 130 |
| car_attr INT8 | 206 | 258 | 268 / 266 (**độ chính xác hỏng**: cosine 0.62–0.84) |

Nên pi5 chỉ dùng b1 + nhiều context mỗi core (slot k → core k % 3): 2 context lúc đầu, từ 2026-11-24 là 3 (`--npu-threads 9`, xem cuối file).

### Thay đổi engine cho pi5

| Thay đổi | Lý do |
|---|---|
| `--npu-threads 9` mặc định (trước 6), tối đa 12 context mỗi graph | 3 context mỗi core (2026-11-24) |
| Staging buffer của detector = số luồng NPU + 2 | 3 buffer chỉ nuôi được một nửa số context |
| NPU busy tính theo core (một core chỉ tính một lần dù 2 context cùng chờ), `npu_ms` mỗi camera tính theo core-ms | ngân sách 2700 core-ms/s |
| `--crop-inflight 3`: 3 batch crop của mỗi model chạy cùng lúc | 1 batch mỗi lần giới hạn ~50–65 crop/s |
| Crop luôn được `--crop-npu-share` (0.3) kể cả khi detector đang chờ | khi NPU bão hoà, crop bị bỏ đói (chỉ chạy 116/24 000 crop biển) |
| vehicle_attr chạy trên NPU (FP16 RKNN) thay vì ONNX Runtime CPU | pi5 không có ORT CIX; FP16 cosine 0.9998 |
| `vpu_direct` / `vpu_nv12` / `vpu_dsl` tắt, OSD dùng `h264_rkmpp` | các đường này chỉ có trên VPU CIX |

Model mới convert trên pi5 (`~/tuyen/rknn2`, toolkit 2.3.2), độ khớp NPU so với FP32:

| Model | Kết quả |
|---|---|
| vehicle_det veh2c **320x320** | hộp cosine 0.996, điểm ≥ 0.3 khớp 88 %. Bản 640x384 của pi6 tốn khoảng 2.4 lần, 8 cam @20 không đủ |
| head_det 320 | khớp 186/195 |
| face_det p26 | điểm khớp 31/32, điểm mốc cosine 0.998 |
| car_attr FP16 | cosine 0.9998 |

### Tải end-to-end (engine trực tiếp)

Nguồn: 2688x1520 H.264 20 fps (198 ve2–ve6). Cam xe: vehicle_det + plate_det → plate_ocr + vehicle_attr. Cam người:
coco6 (person). Có vùng biển (crop_only cho xe có tâm trong vùng 0.1–0.9 × 0.45–0.95).

| Cấu hình | Xe fps min/tb | Người fps | NPU thật (debugfs) | Biển/s | Thuộc tính/s | Nhiệt |
|---|---|---|---|---|---|---|
| 8 xe @20 + 4 người @15, **3 luồng NPU**, không vùng | 9.5 / 14.3 | 15 | 63–64 % | ~0 | ~0 | 76 °C |
| 8 xe @20 + 4 người @15, 6 luồng, không vùng (trước khi sửa crop) | 16.9 / 19.3 | 15 | 85–86 % | ~0 (bỏ 23 k crop) | 0.15 | 78 °C |
| 8 xe @20 + 4 người @15, 6 luồng, vùng biển | 10.4 / 15.2 | 15 | 79–83 % | 7.4 | 2.6 | 81 °C |
| 8 xe @20 + **4 người @10**, 6 luồng, vùng biển | 15.6 / 18.5 | 10 | 79–83 % | 8.5 | 2.8 | 80 °C |
| 10 xe @20 + 4 người @15, không vùng | 9.2 / 12.8 | 15 | 75–77 % | ~0 | ~0 | **86 °C** |

Kết luận: với bộ model pi6 hiện tại, pi5 đang ở trần NPU (~2200 core-ms/s thực dùng được). Phần tốn nhất:

| Model | Lượng | core-ms/s |
|---|---|---|
| vehicle_det | 160 fps | ~1250 |
| coco6 640x384 (người) | 4 × 15 fps | ~960 (16 ms/frame) |
| plate_det 512 | ~19 crop/s | ~320 (17 ms/crop) |

Muốn đủ 8 xe @20 + 4 người thì cần ít nhất một trong các cách sau:
1. Model người 320, khoảng 8 ms thay vì 16.
2. Cam người @10 fps.
3. Thay plate_det 512 bằng kpt_plate_320 (4.3 ms; decoder keypoint của ALPR cũ). **Đã làm**: xem mục plate_kpt
   bên dưới.

Nhiệt độ cũng lên 80–86 °C khi đầy tải, nên cần tản nhiệt.

### plate_kpt: tìm biển bằng keypoint thay cho plate_det 512 (2026-11-23)

Engine có thêm loại model `plate_kpt` (`engine/src/models/plate.{hpp,cpp}`, `crop.cpp`). Đây là model keypoint
biển số của ALPR pi5 cũ (yolo11n-pose 320, file `kpt_plate_320_i8` đổi tên thành `kpt_plate_320_b1_int8.rknn`):
tìm 4 góc biển trên crop xe, nắn thẳng biển bằng phép biến đổi phối cảnh, rồi đưa cho `plate_ocr` như cũ.

- Manifest pi5 giữ id `plate_det` nhưng đổi `type: plate_kpt`. Nhờ vậy core/aiboxd (định tuyến theo `provides` và id,
  `cost_ms`) và `plate_ocr` (`after: plate_det`) không phải sửa. Cổng biển (plate gate), hàng đợi ưu tiên,
  `crop_only`, `skip_crop`, `plate_interval_s` dùng chung. Attr `plate` giữ nguyên các trường, thêm `quad`.
  Type `plate_det` vẫn chạy như trước (manifest pi6).
- Output graph (`rknn_attrs`): 9 tensor NCHW INT8; với mỗi stride 8/16/32 có `box` [1,64,h,w] (không dùng),
  `cls` [1,1,h,w] (sigmoid, zp -128) và `kpt` [1,12,h,w] (TL TR BR BL × (x, y, vis), giá trị thô). Giải mã giống
  `rk_infer_pose`: x = (raw·2 + gx)·stride, vis = sigmoid. Engine đọc output bằng `NpuKind::Pose` (không
  requant ×255), nên bản FP16 cũng đọc đúng.
- Ngưỡng giống `plate_kpt_i8f16.yaml` và `locate_kpt`: conf 0.5 (`--plate-kpt-conf`), vis 0.5 (`--plate-kpt-vis`),
  ROI x 0.15–0.85, y 0.35–1.0, lề 2 % (`--no-plate-kpt-roi` để tắt), loại biển chạm viền crop, biển nhỏ nhất
  16×8, nắn thẳng tối đa 1024×384. Nếu có góc vis < 0.5 thì cắt theo khung bao.
- Sửa kèm trong `npu.cpp`: `fetch()` trước đây chỉ lấy tối đa 8 output, nên graph 9 output làm RKNN báo lỗi
  `output index out of range` và engine thoát. Nay lấy tối đa 16 output, graph có hơn 16 output bị từ chối lúc load.

Đo trên pi5 (`engine/tests/plate_kpt_check.cpp`, core 0, lúc aibox-core vẫn đang chạy):

| Model | Độ trễ, 1 context | core-ms/crop, 2 context/core |
|---|---|---|
| plate_kpt 320 | 7.1 ms | **5.6** |
| plate_det 512 | 10.6 ms | 10.3 |
| plate_ocr 256 | 3.6 ms | 3.4 |

A/B trong cùng một engine, cùng lúc, 2 camera cùng nguồn ve7 (clip giao thông 1080p lặp lại, 15 fps, khung giải mã
1280×720). Mỗi lần chạy khoảng 90 s. Cột "track có biển hợp lệ" đếm số track có ít nhất một text hợp lệ (`good`).

| Lần chạy | plate_det: text/s (hợp lệ/s) | plate_kpt: text/s (hợp lệ/s) | Track có biển hợp lệ det / kpt |
|---|---|---|---|
| 1 | 1.69 (1.01) | 1.62 (0.87) | 22 / 20 |
| 2 | 1.22 (0.64) | 1.10 (0.55) | 20 / 15 |
| 3, kpt không ROI | 1.66 (0.89) | 1.68 (0.83) | 25 / 24 |

`char_conf` trung bình như nhau (0.72). plate_kpt tìm thấy biển ở 73 % crop xe, plate_det ở 79 %. ROI của ALPR
làm mất khoảng 7 % số text hợp lệ trên góc quay này. Trong cùng một lần chạy, hai bên đọc được cùng các biển chính:
14A84197, 14A90678, 14C23965, 14K11587, 14K119831, 36A143315. Chưa có nhãn chuẩn nên chưa so được độ chính xác thật.

### Còn mở (2026-11-23)

- mosquitto 2.0.11 (Ubuntu 22.04) mở cổng websockets 9001 ra mọi địa chỉ, dù cấu hình là `127.0.0.1`
  (`bind_interface lo` không có tác dụng). Cần chặn bằng firewall, hoặc dùng mosquitto ≥ 2.0.18.
- Credit AI (`MAX_CREDITS`) và `cost_ms` cần đo lại bằng `npu_history` sau 24 h chạy thật.
- Chưa test qua web/core: luật vùng cấm, đám đông, ngược chiều, và vùng biển thật từ core.
- plate_kpt: phải chép `kpt_plate_320_b1_int8.rknn` (bản đổi tên của
  `~/tuyen/xaphuong/vehicle/run/resources/weights/kpt_plate_320_i8.rknn`) vào `/var/lib/aibox/models` (ví dụ
  `install-next.sh --models DIR`). Nếu thiếu file, chức năng biển số báo không khả dụng. Còn phải đo độ chính xác
  kpt và plate_det trên tập có nhãn, và xem có nên nới ROI cho góc quay rộng không.

### Tối ưu model cho pi5 (2026-11-23, chiều)

**pi6 mạnh hơn pi5 nhiều.** Cùng model `vehicle_det` 640x384:

| Box | Thông lượng | Điều kiện |
|---|---|---|
| pi6 | ~600 khung/s | 40 cam x 15 fps, NPU 92 % |
| pi5 | ~145 khung/s | 3 core, 2 context mỗi core |

Với coco6 khoảng cách còn lớn hơn. Vì vậy pi5 không chạy được model ở đúng imgsz của pi6.
- Đo lại chi phí bằng rkbench (C, 2 context mỗi core). Các `cost_ms` cũ 16 / 17 (đo bằng rknnlite Python) đã bị đội lên.
- Kết quả: coco6 640x384 = 10.6 core-ms; plate_det 512 = 10.1; digit = 3.4; car_attr FP16 = 25.

**Kích thước ảnh đầu vào.** Export bằng đúng script pi6 (`export_vehicle.py`, `export_coco6.py` + `export_dfl.py`, có
static Split). Recall so với FP32 640x384 của pi6 (`models/build-rknn/bench/deteval.py`, `imgsz_study.sh`):

| vehicle_det | core-ms | recall xe ≥ 128 px | 64–128 px | < 64 px |
|---|---|---|---|---|
| 320x320 (trước) | 9.3 | 0.77 | 0.35 | 0.29 |
| **416x256 (chọn)** | **9.4** | **0.82** | **0.51** | 0.32 |
| 480x288 | 11.4 | 0.86 | 0.61 | 0.38 |
| 640x384 (pi6) | 18.6 | 0.90 | 0.89 | 0.86 (INT8 vs FP32) |

| coco6, lớp người | core-ms | recall (khung đông người) |
|---|---|---|
| 448x256 | 5.8 | 0.68 |
| 512x288 | 7.1 | 0.71 |
| **640x384 (giữ như pi6)** | **10.6** | **0.995** |

Thu nhỏ coco6 thì mất khoảng 30 % số người, kể cả người lớn trong khung đông, nên giữ 640x384 và hạ fps
(`fps_max` 10).

**Biển số:** `plate_kpt` (kpt_plate_320 của ALPR) thay cho plate_det 512, tốn 5.6 core-ms thay vì 10.3. Đọc được
gần bằng nhau (A/B trên ve7, tắt ROI: 24 so với 25 xe có biển tốt).

**Thử và bỏ:**

| Cách | Kết quả |
|---|---|
| 3 context mỗi core | +3.7 % |
| Zero-copy (`rknn_set_io_mem`) | +2 % |
| Batch | 0–5 % |

Thử xem có giảm xung không: không. NPU giữ 1000 MHz và CPU 2256 MHz suốt 5 phút tải, nhiệt tối đa 79–85 °C, điểm trip
75/85 °C. Giới hạn chính là tính toán của NPU (~83 % theo debugfs khi engine đã bão hoà).

**Tải end-to-end sau tối ưu** (8 cam xe 2688x1520 @20 + 4 cam người, có vùng biển, plate_kpt, vehicle_attr FP16):

| Cấu hình | Xe fps min/tb | Người | Biển/s | Thuộc tính/s | crop bỏ | e2e p95 |
|---|---|---|---|---|---|---|
| người @15 | 10.0 / 15.0 | 15 | 8.1 | 2.6 | 0 | 171 ms |
| người @10 | 15.8–16.6 / 18.7–19.0 | 10 | 8.5 | 2.6 | 0 | 143 ms |
| **người @8** | **18.7 / 19.6** | 8 | 8.6 | 2.7 | 0 | 113 ms |
| người @10, không vùng biển | 10.1 / 14.8 | 10 | 15.1 | 2.5 | 3374 | 173 ms |

Khuyến nghị cho pi5:
- 8 cam xe @20 + 4 cam người @8–10 fps.
- **Bắt buộc có vùng đọc biển**; không có vùng thì mọi xe đều bị đọc và cam xe tụt fps.
- Nên có quạt: nhiệt 80–85 °C khi đầy tải.

### NPU có được dùng hết chưa? (2026-11-24)

**Phần cứng.** RK3588 có NPU 6 TOPS (3 core × 2 TOPS INT8, tối đa 1 GHz). NPU của CIX P1 (pi6) khoảng 30 TOPS, nên pi6
nhanh hơn ~4–5 lần là đúng với thông số. Với cùng ảnh 640x640, tốc độ của pi5 gần bằng số Rockchip công bố
(rknn_model_zoo, 1 core):

| Model | Rockchip công bố | pi5 đo, quy ra 640x640 |
|---|---|---|
| yolo11s | 34.6 fps | ~32 fps |
| yolo11n | 64 fps | ~56 fps |

Runtime 2.3.2 là bản mới nhất, NPU chạy 1000 MHz. DDR tự lên 2400 MHz khi có tải; đặt governor `performance`
không nhanh hơn.

**Từng layer.** Profile bằng `models/build-rknn/bench/rkprof.cpp` (RKNN perf detail), rồi tính bằng `macs.py`.
- Mọi op đều chạy trên NPU; CPU chỉ làm vài reshape, khoảng 0.1 ms.
- Hiệu suất MAC so với đỉnh 1024 MAC/clk mỗi core:

| Model | Hiệu suất MAC |
|---|---|
| yolo11s 416x256 | 29 % |
| yolo11n coco6 640x384 | 17 % |
| kpt / digit / car_attr | 9–13 % |

- Concat + Split + Add chiếm 15–20 % thời gian. Đây là các op chép bộ nhớ của khối C3k2.
- Layer đầu (ảnh 3 kênh) dùng 2–4 % MAC: chiếm 10 % thời gian của coco6 và 5 % của vehicle_det.
- Vì thế chi phí trên RKNN tăng theo số pixel × số layer, không theo GFLOPs: yolo11n 640x384 (1.9 GMAC) tốn hơn
  yolo11s 416x256 (2.8 GMAC).

**Batch.** RKNN chạy batch tuần tự trên core. Một context b8 trên cả 3 core chỉ đạt 253 khung/s, trong khi 6 context
b1 đạt 351 khung/s (`results/batch`). Vì vậy pi5 dùng b1 với nhiều context song song. Scheduler kiểu pi6 vẫn gom
khung của mọi camera theo model; mỗi item là một job NPU.

**Engine mới là chỗ mất nhiều nhất.** Đo engine với 14 cam xe 2K @20 fps, chỉ detector, không crop:

| | Khung xe/s | NPU bận | CPU |
|---|---|---|---|
| rkbench (riêng NPU) | 313 (277 khi có 12 luồng giải mã MPP) | 90 % | – |
| engine, snapshot 1910x1080 | 167 | 72–78 % | 76 % |
| engine, snapshot 1904x1076 | 209 | 85 % | 49 % |
| + 8 context (3/3/2 mỗi core) | 217 | 92/93/85 % | 42 % |

- **Nguyên nhân:** 2688x1520 thu nhỏ thành 1910 px chiều rộng, không chia hết cho 16. RGA3 ghi RGB888 theo stride
  16 px, nên `vdec.cpp` phải chép lại từng dòng (6 MB mỗi khung, 1.7 GB/s với 14 cam). CPU bận khiến các luồng NPU
  chậm nạp job tiếp theo.
- **Sửa:** `Camera::resolve` giữ chiều rộng snapshot là bội số của 16 khi có thu nhỏ.
- **Thêm:** mặc định 9 luồng NPU (3 context mỗi core, `kNpuSlots` = 12). RAM còn trống 6.9 GB sau khi nạp đủ
  9 model.

**Tải end-to-end sau sửa** (8 cam xe 2K @20 + 4 cam người, có vùng biển, plate_kpt):

| Cấu hình | Xe fps min/tb | Biển/s | Thuộc tính/s | e2e p95 | NPU | CPU | Nhiệt |
|---|---|---|---|---|---|---|---|
| người @10, 6 luồng (trước: 15.8 / 18.7, 143 ms) | 19.7 / 19.9 | 8.9 | 2.6 | 71 ms | 78–85 % | 34 % | 75 °C |
| **người @10, 9 luồng** | **20.0 / 20.0** | 8.7 | 2.6 | 64 ms | 78–86 % | 33 % | 78 °C |
| người @15, 9 luồng (trước: 10.0 / 15.0) | 18.3 / 19.5 | 8.3 | 2.6 | 139 ms | 92–94 % | 35 % | 79 °C |
| 10 xe + 4 người @10, 9 luồng | 11.8 / 16.2 | 12.4 | 3.7 | 173 ms | 91–93 % | 48 % | 82 °C |

Kết luận: 8 cam xe @20 + 4 cam người @10 chạy đủ, NPU còn ~10 % dư; người @15 gần đủ. 10 cam xe vượt khả năng NPU.
Engine mới đã cài trên pi5; bản cũ ở `/opt/aibox/engine/build/aibox-engine.bak-20261124`.

Còn có thể làm:
- Ghi RGA vào frame pool cấp từ dma-heap thay vì địa chỉ ảo. Mỗi frame sẽ bớt bước pin trang và flush cache
  (thời gian sys ~15 %).
- Thay layer đầu bằng space-to-depth. Cần export và huấn luyện lại model.

### Giữ khung 2K cho đọc biển (2026-11-24, chiều)

Trước đây camera 2688x1520 bị thu xuống 1904x1076 RGB, và core còn ép giới hạn "HD 1920x1080" cho camera đọc biển.
Crop xe, ảnh biển nắn thẳng cho OCR và ảnh sự kiện đều cắt từ khung này, nên biển mất ~30 % độ phân giải mỗi chiều.

**Bây giờ:**
- **Khung NV12 gốc 2688x1520.** RGA chép thẳng từ buffer của MPP vào frame pool (`vdec.cpp`). Dung lượng 6.1 MB,
  bằng RGB 1904x1076, nên RAM và băng thông không tăng.
- **Giới hạn mặc định** của engine là 2688x1520 (`--snap`). Yêu cầu `snap` của core chỉ nâng giới hạn, không hạ.
- **Phát hiện xe** nhận ảnh letterbox lấy mẫu trực tiếp từ NV12 trên CPU.
- **Crop xe, biển, mặt** đổi màu riêng vùng được cắt (`Frame::region_rgb`).
- **Ảnh chụp (snap)** nén bằng bộ JPEG phần cứng của RK3588 (`mppjpeg.cpp`, 4 core jpege), 2 luồng chụp. Nếu thiếu
  MPP thì nén thẳng YCbCr bằng libjpeg (`write_jpeg_nv12`).

**Tải** (8 xe 2K @20 + 4 người @10, có vùng biển, 9 luồng NPU, 180 s mỗi bài; `eng_load.py`):

| Engine | Xe fps min/tb | CPU | e2e p95 | Track có biển đúng định dạng | + conf ≥ 0.7 |
|---|---|---|---|---|---|
| RGB 1904x1076 | 19.9 / 20.0 | 37 % | 68 ms | 378 / 549 (68.9 %) | 344 (62.7 %) |
| **NV12 2688x1520** | 19.9 / 19.9 | 41 % | 74 ms | **405 / 549 (73.8 %)** | **360 (65.6 %)** |

Biển trong luồng test rộng ~47 px ở 2K (~33 px ở 1904). Biển càng nhỏ thì 2K càng có lợi. So sánh bằng
`plates_ab.py` trên `plates.jsonl` của `eng_load.py`.

**JPEG một khung 2688x1520** (q85, core A76; `engine/tests/jpeg_nv12_bench.cpp`):

| Cách nén | Thời gian |
|---|---|
| NV12 → RGB → libjpeg | 65 ms |
| NV12 → libjpeg (raw YCbCr) | 54–57 ms |
| **MPP jpege** | **12.5–13.8 ms**, phần lớn là chép 6 MB vào buffer MPP |

**Tải ảnh chụp** (cùng cấu hình, `eng_load.py --snaps N`):

| Engine | Ảnh/s | Trễ p50 / p95 / max | Xe fps min/tb | Nhiệt |
|---|---|---|---|---|
| RGB 1904, libjpeg 1 luồng | 30 | 17 / 25 / **1787** ms | 19.7 / 19.7 | 76 °C |
| 2K NV12, MPP 2 luồng | 30 | 20 / 37 / 114 ms | 19.7 / 19.9 | 81 °C |
| 2K NV12, MPP 2 luồng | 60 | 22 / 40 / 68 ms | 18.7 / 19.6 | **86 °C** |

Ở 60 ảnh/s, phần chép frame (6 MB mỗi ảnh) chiếm băng thông DDR làm NPU chậm lại. Muốn bỏ cả bước chép thì frame
pool phải cấp từ dma-buf (MPP / dma-heap), để RGA ghi và JPEG đọc thẳng.

Box không quạt đã chạm 85–86 °C (điểm trip) khi đầy tải: **bắt buộc có quạt**.

### Khung dma-buf: không còn bước chép nào (2026-11-24, tối)

Khung NV12 2K giờ nằm trong dma-buf CPU-cached cấp từ `/dev/dma_heap` (`dmabuf.cpp`). Thứ tự ưu tiên heap là `system`
(cần root), rồi `system-dma32` (user `aibox` mở được nhờ rule udev của Rockchip).
- RGA ghi vào khung theo fd.
- CPU đọc qua mmap. Cache được invalidate một lần sau khi RGA ghi (`DMA_BUF_IOCTL_SYNC`). CPU không bao giờ ghi
  vào pixel của khung.
- Bộ nén JPEG phần cứng đọc thẳng fd (`MppJpeg::encode_nv12_fd`); JPEG ra giống hệt đường chép.
- Tắt bằng `--no-dma-frames`, khi đó dùng bộ nhớ thường + chép như trước. Nếu cấp phát lỗi, engine tự quay về bộ
  nhớ thường và ghi log một lần.

8 xe 2K @20 + 4 người @10, có vùng biển, kèm yêu cầu chụp ảnh liên tục:

| Khung | Ảnh/s | Xe fps min/tb | NPU | CPU | e2e p95 | Trễ ảnh p50 / p95 / max | Nhiệt |
|---|---|---|---|---|---|---|---|
| dma-buf | 30 | 19.9 / 20.0 | 78–85 % | 46 % | 74 ms | 17 / 35 / 278 ms | 76 °C |
| **dma-buf** | **60** | **19.9 / 19.9** | 81–88 % | 53 % | **88 ms** | 18 / 37 / 64 ms | 83 °C |
| bộ nhớ thường + chép | 60 | 18.3 / 19.4 | 88–91 % | 60 % | 143 ms | 23 / 41 / 93 ms | 86 °C |

- Đọc biển không đổi (72.7–74.3 % xe có biển đúng định dạng), ảnh chụp kiểm tra bằng mắt sạch. Tức là đồng bộ cache
  đúng.
- Bản thân việc nén JPEG gần như không nhanh hơn (10.7 ms với fd, 10.8–11.4 ms khi chép;
  `tests/jpeg_nv12_bench.cpp`).
- Lợi ích nằm ở toàn hệ thống: RGA không còn phải pin trang / flush cache với địa chỉ ảo, và mỗi ảnh chụp không còn
  12 MB đọc-ghi DDR. Nhờ vậy NPU không bị chậm theo.
