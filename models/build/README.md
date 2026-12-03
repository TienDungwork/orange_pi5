# Hướng dẫn build model cho ATIN AI Box (Orange Pi 6 / CIX P1, NPU Zhouyi)

Tài liệu này mô tả cách tạo lại **toàn bộ file `.cix` đang chạy trên box** (`models/manifest.yaml`), từ trọng số
gốc tới file NPU, kèm cấu hình build đúng như bản phát hành. File `.cix`, trọng số và dữ liệu hiệu chuẩn **không nằm
trong git** (nặng); vị trí lưu được ghi ở cuối mỗi mục.

| id (manifest) | Mô hình gốc | Đầu vào | Batch | Độ chính xác | File trên box |
|---|---|---|---|---|---|
| `coco6_det` | YOLO11n COCO (6 lớp: person, bicycle, car, motorbike, bus, truck) | 640x384 NHWC u8 | 2/4/8 | INT8 | `yolo11n_coco6dfl_640x384_b{2,4,8}_int8.cix` |
| `face_det` | YOLOv8n-face (5 điểm mốc) | 320x320 NHWC u8 | 1/2/4/8 | INT8 | `yolov8n_face_dflraw_320_b{1,2,4,8}_int8.cix` |
| `face_emb` | ArcFace w600k_r50 (insightface buffalo_l) | 112x112 NCHW i16 | 1/2/4/8 | INT16 | `arcface_b{1,2,4,8}_int16_noprof.cix` |
| `vehicle_det` | YOLO11s P3/P4 xe (ALPR pi5, 2 lớp: car, motorbike) | 640x384 NHWC u8 | 2/4/8 | INT8 | `yolo11s_vehdfl_640x384_b{2,4,8}_int8.cix` |
| `plate_det` | YOLO11n P3/P4 biển số (ALPR pi5) | 512x512 NHWC u8 | 1/4/8 | INT8 | `plate_512_b{1,4,8}_int8.cix` |
| `plate_ocr` | YOLO11n P3/P4 ký tự 0-9 A-Z (ALPR pi5) | 256x256 NHWC u8 | 1/4/8 | INT8 | `digit_256_b{1,4,8}_int8.cix` |
| `fire_smoke` | YOLO11s lửa/khói (Novaland, 2025-12-08) | 640x384 NHWC u8 | 1/4/8 | INT8 | `yolo11s_fsdfl_640x384_b{1,4,8}_int8.cix` |

## 1. Môi trường

- **Máy build:** cần x86_64 + GPU NVIDIA (bản build hiện tại làm trên máy 191, RTX 3090). Image Docker
  `tuyennt268/cix-builder:ubuntu22.04-x86_64-cix-cuda` (cixbuild 6.1.3407, torch 2.7 cu126) — dựng từ
  `common/Dockerfile`, xem `common/BUILDER_IMAGE.md`. Bộ CIX NOE SDK (`cix_noe_sdk_25_q3_release.tar.gz`) là của
  CIX, không có trong repo.
- **Máy export ONNX / tạo dữ liệu hiệu chuẩn:** Python 3.10+ có `ultralytics`, `torch`, `onnx`, `onnxruntime`,
  `opencv-python`, `numpy` (chạy CPU cũng được; trên PC dev hiện có ultralytics 8.4.98).
- **Quy tắc khi chạy builder:**
  - `docker run --rm --network none --gpus all` — **không** bao giờ dùng mạng Docker trên dải 192.168.x.
  - Chạy **root** trong container (để cixbuild chmod được tool), cuối cùng `chown` lại cho user.
  - Trên máy dùng chung (191): không `pkill -f`, chỉ dọn file của mình.

`common/build_runs.sh` build song song nhiều cấu hình, mỗi cấu hình trong `run_<tên>/` riêng:

```bash
# trên máy build (cần docker + GPU): thư mục làm việc chứa model/ (ONNX), datasets/ (.npy hiệu chuẩn), cfg/
cd /home/atin/project/trungtuyen/pi-cix/build-<model>
cp <repo>/models/build/common/build_runs.sh .
./build_runs.sh <tên cfg 1> <tên cfg 2> ...   # tên = file cfg/<tên>.cfg, không có đuôi
# script tự chạy image builder (--network none --gpus all, root rồi chown lại),
# mỗi cfg trong run_<tên>/ có symlink model/ datasets/; kết quả: <tên>.cix, build_<tên>.log, graph_<tên>.json
```

Log phải kết thúc bằng `build success` và `Total errors: 0`; dòng cuối in `qinfos` (scale/zero-point vào ra) và
`output tensors cosine` so với FP32 (nên ≥ 0.99). Build mất 2–11 phút/cấu hình.

## 2. Các nguyên tắc rút ra (quan trọng)

1. **`profile = False`** trong `[GBuilder]`. Bản có profile chậm hơn 0.6–1 ms/lượt và file to gấp đôi; kết quả
   giống hệt.
2. **Cắt graph trước bước giải mã box (DFL).** Phần softmax/expectation của DFL lượng tử hoá INT8 rất tệ trên NPU.
   Graph chỉ xuất `box [B,64,A]` (logit DFL thô, kênh = side*16+bin, side l,t,r,b) và `cls [B,N,A]` (sau sigmoid);
   engine giải mã trên CPU (`engine/src/models/yolo_det.cpp`, `face.cpp`, `plate.cpp`). Thứ tự anchor: stride 8,
   rồi 16, rồi 32 (theo hàng y rồi x).
3. **Đầu vào NHWC float [0,1]** trong ONNX → cixbuild lượng tử thành UINT8 scale 255, nên runtime đưa thẳng byte RGB
   đã letterbox (không chuẩn hoá trên CPU).
4. **Dữ liệu hiệu chuẩn phải giống hệt lúc chạy:** letterbox căn giữa, viền đen (biển số: viền 114), cùng kích
   thước, RGB, float32 [0,1]. Lọc bỏ khung đen/hỏng (video RTSP test có đoạn đen → input_scale sai).
5. **Đầu ra sigmoid dùng chiến lược `extrema`** (`calibration_strategy_for_activation = mean & <{tên node sigmoid}:extrema>`),
   nếu không điểm số bị cắt trần (vd. 0.87).
6. **Batch nhỏ dùng lại thống kê của b8** (`statistic_file = datasets/<...>_b8_statistic_info.npy`): build b8 trước
   (`save_statistic_info = True`), rồi b1/b2/b4 trỏ vào file thống kê đó → cùng scale, sai số như b8.
7. **ArcFace phải INT16** (INT8 và mixed precision đều làm giảm độ chính xác nhận diện rõ rệt).
8. Sau khi build, **đối chiếu với FP32 trên dữ liệu thật** (không chỉ cosine của cixbuild) trước khi đưa lên box.

## 3. Từng model

Mọi lệnh dưới đây chạy trong thư mục build của model (copy script + `cfg/` từ repo vào đó); script đọc/ghi
đường dẫn tương đối `model/`, `datasets/`, `samples/`, `frames/`.

### 3.1 `coco6_det` — người (thư mục `coco6_det/`; đồ thị vẫn 6 lớp COCO, box chỉ dùng person từ 2026-10-23)

```bash
# 1) ONNX (PC): export ultralytics -> NHWC + chỉ giữ 6 lớp COCO (0,1,2,3,5,7) -> cắt trước DFL
python export_coco6.py --weights yolo11n.pt --batches 2 4 8      # model/yolo11n_coco6_640x384_b{B}.onnx
python export_dfl.py --batches 2 4 8                             # model/yolo11n_coco6dfl_640x384_b{B}.onnx
# 2) Hiệu chuẩn: ảnh JPG trích từ video camera (lọc khung đen), nhiều nguồn trộn GLOB:SỐ_LƯỢNG
python make_calib.py --source "frames/ngon/*.jpg:60" --source "frames/ngon2/*.jpg:60" \
  --source "frames/tiepquy/*.jpg:60" --source "frames/hcm/*.jpg:75" --source "frames/thanhxuan/*.jpg:75" \
  --source "frames/mot1703/*.jpg:75" --source "frames/mot1708/*.jpg:75" \
  --output datasets/calib_mix_rgb_640x384.npy                    # ~453 khung sau lọc
# 3) Build (191): b8 trước (ghi thống kê), rồi b2/b4 dùng thống kê b8
./build_runs.sh yolo11n_coco6dfl_640x384_b8_int8np
./build_runs.sh yolo11n_coco6dfl_640x384_b2_int8s8 yolo11n_coco6dfl_640x384_b4_int8s8
# đổi tên khi phát hành: *_b8_int8np.cix / *_b{2,4}_int8s8.cix -> yolo11n_coco6dfl_640x384_b{8,2,4}_int8.cix
```

Trên 191: `/home/atin/project/trungtuyen/pi-cix/build-yolo11n-coco6-dfl/` (`release/`, `yolo11n.pt`,
`frames/` = 700 ảnh nguồn hiệu chuẩn (ngon, ngon2, tiepquy, hcm, thanhxuan, mot1703, mot1708; file .npy hiệu chuẩn
tạo lại bằng `make_calib.py`), **giữ `datasets/b8_statistic_info.npy`** — thiếu nó thì b2/b4 không build lại y hệt được).
Model thử nghiệm cũ (person / zone / badgood, tháng 8–10) đã dọn ngày 2026-10-20; trọng số tự train `badgood_v5s_320.pt`
giữ ở `pi-cix/archive/badgood/`.

### 3.2 `face_det` — tìm mặt + 5 điểm mốc (thư mục `face_det/`)

```bash
# 1) ONNX gốc từ repo yolov8-face (fork derronqi, ultralytics 8.0.134), trọng số yolov8n-face.pt
python export_face_p1.py <repo yolov8-face> <repo>/yolov8n-face.pt 320 model/   # yolov8n_face_p1_320_b{1,8}.onnx
# 2) Viết lại đầu ra cho NPU (bỏ ScatterND), đổi batch, rồi cắt trước DFL (biến thể "raw": điểm mốc thô)
python clean_face_head.py model/yolov8n_face_p1_320_b8.onnx model/yolov8n_face_p2_320_b8.onnx
for b in 1 2 4; do python make_batch.py model/yolov8n_face_p2_320_b8.onnx model/yolov8n_face_p2_320_b$b.onnx $b; done
for b in 1 2 4 8; do python export_face_dfl.py raw $b; done      # model/yolov8n_face_dflraw_320_b{B}.onnx
# 3) Hiệu chuẩn: crop nửa thân trên quanh mặt (SCRFD det_10g.onnx của insightface) + một số khung đầy đủ, letterbox 320
python make_facedet_calib.py det_10g.onnx 320 datasets/calib_facedet_320.npy <ảnh ...>
# 4) Build: b8 trước, rồi b1/b2/b4 dùng datasets/dflraw_b8_statistic_info.npy
./build_runs.sh yolov8n_face_dflraw_320_b8s
./build_runs.sh yolov8n_face_dflraw_320_b1s yolov8n_face_dflraw_320_b2s yolov8n_face_dflraw_320_b4s
# phát hành: *_b{B}s.cix -> yolov8n_face_dflraw_320_b{B}_int8.cix
```

Đầu ra: `box [B,64,2100]` int8, `score [B,1,2100]` u8 (sigmoid), `kps [B,15,2100]` int8 thô; engine giải mã điểm mốc
`x = (2*raw + gx) * stride`. So với bản giải mã trong graph: IoU box với FP32 0.70 → 0.96.
Trên 191: `build-yolov8n-face/` (`release-v3/`, `datasets/dflraw_b8_statistic_info.npy`).

#### 3.2b `face_det` YOLO26n-pose (thư mục `face_det/pose26/`, manifest `output.format: yolo26_pose`, từ 2026-10-23)

Trọng số `face_kpt320_yolo26n_pose.pt` (ATIN tự train, ultralytics 8.4.82, 1 lớp face, 5 điểm mốc, 320; đầu one2one
không cần NMS, `reg_max = 1` nên không có DFL). Chỉ nạp .pt trong docker `--network none`.

```bash
# 1) ONNX (ultralytics 8.4.x, CPU): NHWC [0,1], cắt trước mọi bước giải mã (không TopK/Gather), C2f/C3k2 dùng Split
python export_pose26.py face_kpt320_yolo26n_pose.pt model 1 2 4 8     # model/pose26raw_320_b{B}.onnx
#    box [B,4,2100] l,t,r,b (đơn vị stride), score [B,1,2100] sigmoid, kps [B,10,2100] x,y thô:
#    x = (raw + gx + 0.5) * s. Parity với đầu ra end2end của PyTorch được kiểm tra trong script.
# 2) Hiệu chuẩn: 224 crop đầu thật (sự kiện pi6 2026-10-22) letterbox 320 viền đen, float32 [0,1] -> datasets/calib_headcrops_320.npy
# 3) Build: mỗi batch tự hiệu chuẩn (statistic_file của b8 không dùng được ở lần build đầu)
./build_runs.sh p26_320_b8_int8 p26_320_b4_int8 p26_320_b2_int8 p26_320_b1_int8
```

Cosine cixbuild 0.9996 / 0.99995 / 0.994. INT16 (`weight_bits = activation_bits = 16`) build "thành công" nhưng đầu ra
hỏng (cosine score 0.08) — không dùng. Kích thước b1/b2/b4/b8 = 4.56 / 4.37 / 5.18 / 6.78 MB (yolov8n-face: 4.50 /
4.19 / 4.65 / 5.54). Trên 191: `trungtuyen/facepose/` (`w/`, `model/`, `release/`, `build/cfg`).

### 3.3 `face_emb` — ArcFace (thư mục `face_emb/`)

```bash
# ONNX gốc: w600k_r50.onnx trong insightface buffalo_l (~/.insightface/models/buffalo_l/)
# Hiệu chuẩn: phát hiện mặt bằng SCRFD, căn 112 theo mẫu 5 điểm ArcFace, (x-127.5)/127.5 RGB NCHW
python make_face_calib.py det_10g.onnx datasets/arcface_calib_b8.npy <ảnh mặt ...>
./build_runs.sh arcface_b8np_int16 arcface_b4np_int16 arcface_b2np_int16 arcface_b1np_int16
# phát hành: arcface_b{B}np_int16.cix -> arcface_b{B}_int16_noprof.cix
```

INT16, `calibration_strategy_for_activation = extrema`. Kiểm chứng (2026-10-17): trên LFW / CPLFW / CALFW, NPU khớp FP32
trong 0.05 % (99.78 / 94.38 / 96.08 %), cosine vector trung bình 0.9994. Trên 191: `build-arcface-b8/release-v2/`.

### 3.4 `plate_det` + `plate_ocr` — biển số Việt Nam (thư mục `plate/`)

Nguồn: hệ ALPR trên pi5 (trọng số `best_plate_det_n_p3p4_512.pt`, `digit_n_p3p4_256.pt`, `best_veh_p3p4_320.pt`;
ONNX tham chiếu `onnx/*_rknn.onnx`; logic ghép ký tự `ref/alpr_ref.py`).

```bash
# 1) ONNX (cắt trước DFL, 2 tầng P3/P4); parity so với ONNX tham chiếu của pi5
for b in 1 4 8; do
  python export_alpr_yolo.py weights/best_plate_det_n_p3p4_512.pt 512 $b model/plate_512_b$b.onnx onnx/plate_512_rknn.onnx
  python export_alpr_yolo.py weights/digit_n_p3p4_256.pt        256 $b model/digit_256_b$b.onnx onnx/digit_256_rknn.onnx
done
# 2) Hiệu chuẩn
python veh_crops.py samples/vcrops                 # crop xe (ô tô + xe máy) từ video giao thông, để biển xe máy 2 dòng không bị mất
python make_calib_alpr.py                          # datasets/calib_digit_256.npy (ký tự)
python make_calib_alpr2.py                         # datasets/calib2_plate_512.npy (biển, có thêm xe máy)
# 3) Build: b8 trước, rồi b1/b4 dùng thống kê b8
./build_runs.sh plate_512_v2e_b8 digit_256_b8
./build_runs.sh plate_512_v2e_b1 plate_512_v2e_b4 digit_256_b1 digit_256_b4
# phát hành: plate_512_v2e_b{B}.cix -> plate_512_b{B}_int8.cix ; digit_256_b{B}.cix -> digit_256_b{B}_int8.cix
```

Định dạng đầu ra `yolo11_dfl_p34` (stride 8/16). Kiểm chứng (clip giao thông 4MP, nhãn tự đọc): 74 % xe đọc đúng cả
biển ở ảnh làm việc 1080p. Mô hình thuộc tính xe (`car_attribute_v1`) **không dùng được** trên NPU (INT8/INT16 sai,
FP16 ~300 ms). Trên 191: `build-alpr/` (`release/`, `weights/`, `onnx/`, `samples/`, các file thống kê b8).

### 3.5 `fire_smoke` — lửa / khói (thư mục `fire_smoke/`)

```bash
# 1) ONNX (dùng lại script của coco6_det, giữ cả 2 lớp fire, smoke)
python export_fs.py model/best_fs_yolo11s_08122025.pt           # model/fsdfl_640x384_b{1,4,8}.onnx
# 2) Hiệu chuẩn: 1 khung / 3 s từ video test, mọi khung có lửa/khói + khung thường, tổng 160
ffmpeg -i fs_test_2.mp4 -vf "fps=1/3,scale=960:-2" -q:v 3 frames/fs_test_2_%04d.jpg
python make_calib_fs.py model/best_fs_yolo11s_08122025.pt "frames/*.jpg" datasets/calib_fs_rgb_640x384.npy 160
# 3) Build (3 batch song song)
./build_runs.sh yolo11s_fsdfl_640x384_b8_int8 yolo11s_fsdfl_640x384_b4_int8 yolo11s_fsdfl_640x384_b1_int8
```

Cosine 0.998 (box) / 0.99 (cls). Trên box khớp FP32 97 % số giây có lửa, 94 % có khói; 0 báo nhầm trên 6 cảnh không
cháy. Engine chạy ở stage `lowfps` 2 lần/giây (16 camera = 17.8 % NPU). Bộ lọc X3D-S của hệ gốc (13 khung 160x160,
`x3d_fs_20260330_best.pth`) **chưa** chuyển sang NPU. Nguồn: `/home/atin/hai/backup_198/Hai/fire-smoke-novaland/`
trên 191 (của Hai, chỉ đọc); build tại `build-yolo11s-firesmoke/`.

### 3.6 `vehicle_det` — phát hiện xe riêng cho biển số (thư mục `vehicle_det/`)

Nguồn: mô hình xe của hệ ALPR pi5 (huyquang, 07/2026: YOLO11s-P3P4, train 320 trên `vehicle_10k`, lớp 0 `car` = ô tô
nói chung, 1 `motorbike` = xe máy kể cả người lái; trên pi5 là `veh_320_i8.rknn`). Trọng số `best_veh_p3p4_320.pt`
(cùng file trong `build-alpr/weights/`). Từ 2026-10-23 đây là mô hình xe duy nhất: mọi chức năng xe / biển số dùng nó
(xe buýt, xe tải = `car`; không còn bicycle), coco6 chỉ còn lớp person (docs/ARCHITECTURE.md §2.1).

```bash
# 1) ONNX (PC): NHWC, cắt trước DFL, chỉ 2 tầng stride 8/16 -> box [B,64,A] + cls [B,2,A]; parity với ultralytics
python export_vehicle.py best_veh_p3p4_320.pt --height 320 --width 320 --batches 1 2 4 8   # model/vehdfls_320x320_b{B}.onnx
# 2) Khung hình (lọc khung đen); xe1 = camera cổng thật, traffic = clip 4MP (pi5 zerocopy/traffic.h265),
#    gate = ảnh toàn cảnh sự kiện của 9 camera cổng (vehicle-web pi5), vds = data-calib/vehicle pi5, kcn = veh-out pi5
python grab_frames.py xe1_clip.mp4 frames/xe1 --every 0.4 --end 59.6 --prefix xe1
python grab_frames.py traffic.h265 frames/traffic --every 1.0 --prefix traffic
#    tách tập kiểm tra riêng (không dùng hiệu chuẩn): xe1 >= 48 s, traffic >= 196 s, vds 161-200, 8 ảnh kcn -> eval/
python ../coco6_det/make_calib.py --source "frames/xe1/*.jpg:120" --source "frames/traffic/*.jpg:120"   --source "frames/gate/*.jpg:100" --source "frames/vds/*.jpg:100" --source "frames/kcn/*.jpg:24"   --height 320 --width 320 --output datasets/calib_veh_rgb_320x320.npy   # 464 khung, 570 MB (xoá sau khi build)
# 3) Build (191, 3 batch song song, mỗi batch tự hiệu chuẩn như head_det; ~10-12 phút)
./build_runs.sh yolo11s_vehdfls_320x320_b8_int8 yolo11s_vehdfls_320x320_b4_int8 yolo11s_vehdfls_320x320_b2_int8
# 4) Kiểm tra: FP32 so với coco6 (chọn kích thước vào) và đồ thị lượng tử (optimizer forward) so với FP32
python compare_fp32.py <coco6dfl_640x384_b2.onnx> model/vehdfls_320x320_b1.onnx --match cover
python3 compare_quant.py model/vehdfls_320x320_b8.onnx run_<cfg>/out_<cfg>/internal/<cfg>_quant   # trong image builder
```

Từ 2026-10-23 chạy 320x320 letterbox (như pi5). Bản đầu 640x384 tốn 7.7 ms/khung trên pi6 (fire_smoke YOLO11s
640x384 chỉ 5.2 ms dù nhiều FLOPs hơn). Hai nguyên nhân:
- FLOPs: YOLO11s-P3P4 (6.9 M tham số) 11.6 GFLOPs ở 640x384, 4.8 ở 320x320; fire_smoke 12.8, head_det/coco6
  YOLO11n 3.8 (thop, ultralytics 8.4.98).
- Đồ thị: `export_vehicle.py` gọi torch.onnx trực tiếp, không qua Exporter của ultralytics, nên C3k2 `chunk()` ra
  Shape/Gather/Div + 2 Slice mỗi khối (14 Slice, fire_smoke/head_det: Split). cixbuild biến chúng thành Crop trên TPC
  với LayoutConvertor NCHWC32(T8) quanh mỗi C3k2: 264 LayoutConvertor (fire_smoke 72), DDR feature map 397 MB mỗi
  lần gọi b4 (fire_smoke 279, head_det 131). Không có lớp float/int16 nào (chỉ cảnh báo Split của C2PSA như mọi YOLO11).
  Sửa: C2f/C3k2 dùng `forward_split` (Split tĩnh) -> bản `vehdfls_*`; `--chunk` tạo lại đồ thị cũ.
Bản 320x320 (Split): DDR 110 MB mỗi lần gọi b4, LayoutConvertor 84 (b4).

Recall FP32 so với coco6 640x384 trên 124 khung kiểm tra (conf 0.35, khớp IoU >= 0.5 hoặc hộp coco6 nằm >= 80 % trong
hộp xe), INT8 b4 so với FP32 (tỉ lệ hộp FP32 khớp), và chi phí NPU đo trên pi6 (`npu_cost.py`: engine riêng, aibox-core
dừng, 8 camera clip traffic 2K x 15 fps, cost = npu_busy / khung; tất cả bản Split trừ dòng chunk):

| vào | GFLOPs | DDR b4 | cost_ms pi6 | recall | >= 96 px | INT8 b4 | b8 |
|---|---|---|---|---|---|---|---|
| 640x384 chunk (bản đầu, b2/4/8) | 11.6 | 397 MB | 7.27 (chỉ b4: 8.07) | 0.82 | 0.91 | 0.95-0.975 (V1, b2-b8) | |
| 640x384 Split (chỉ b4) | 11.6 | 263 MB | 6.42 | 0.82 | 0.91 | 0.948 | - |
| 480x288 (b4/8) | 6.5 | 154 MB | 2.80 | 0.78 | 0.90 | 0.992 | 0.973 |
| 416x256 (b4/8) | 5.0 | 112 MB | 2.46 | 0.75 | 0.87 | 0.990 | 0.948 |
| 384x224 (b4/8) | 4.1 | 92 MB | 2.48 | 0.74 | 0.87 | 0.977 | 0.958 |
| **320x320** (b2/4/8, đang dùng) | 4.8 | 110 MB | **1.99** | 0.70 | 0.83 | 0.979 | 0.936 |

So sánh: head_det / coco6 (YOLO11n 640x384) 2.1, fire_smoke (YOLO11s 640x384) 5.2. Engine riêng chỉ chạy được khi
aibox-core dừng (bộ nhớ NPU đầy) và phải chạy bằng `runuser -l aibox` (không có môi trường login thì NOE init_context lỗi).
pi5 (`veh_320_i8.rknn`, batch 1, mỗi camera một nhân NPU): ~11.8 ms p50 mỗi khung gồm RGA + hậu xử lý, 20 fps/camera.
Phần lớn recall mất là xe nhỏ (< 96 px, chủ yếu tập vds/kcn); xe gần cổng (xe1) vẫn 0.91. Nhược điểm đã thấy: vài hộp
`car` rất to giả trên clip traffic (hàng rào đỏ-trắng), ở mọi kích thước.
INT8 320x320 so với FP32 (124 khung, conf 0.35): khớp 99.0 / 97.9 / 93.6 % hộp FP32 (b2 / b4 / b8), IoU trung bình
0.966-0.971, cùng lớp 100 %; cosine cixbuild b2 0.998 / 0.993, b4 0.991 / 0.978, b8 0.992 / 0.972. File: b2 8.1 MB,
b4 8.6 MB, b8 9.6 MB. Engine: định dạng `yolo11_dfl_p34` cho `yolo_det`.
Trên 191: `build-vehicledet/` (`release/`, `src/best_veh_p3p4_320.pt`, `model/`, `cfg/`, `frames/`, `eval/`).

#### 3.6b `vehicle_det` bản train lại `veh2c` (YOLO11s 3 tầng, 2026-10-28, chưa đưa lên box)

Trọng số `y11s_320_2c/weights/best.pt` (ATIN train từ `yolo11s.pt`, ultralytics 8.4.191, 320, 80 epoch trên
`vehicle2c`, val P 0.949 R 0.949 mAP50 0.983 mAP50-95 0.855). YOLO11s chuẩn: 3 tầng stride 8/16/32, 9.4 M tham số,
5.4 GFLOPs ở 320 (bản pi5 P3P4: 4.9). Lớp 0 `car`, 1 `motorbike` (đúng thứ tự của box). `export_vehicle.py` tự nhận số
tầng từ Detect; `--tag` đặt tên ONNX, `--class-order` đổi thứ tự lớp đầu ra bằng cách hoán vị kênh conv lớp cuối
(không thêm op) nếu checkpoint khác thứ tự.

```bash
python export_vehicle.py weights/y11s_320_2c_best.pt --height 320 --width 320 --batches 1 2 4 8 --tag veh2c
#   model/veh2c_320x320_b{B}.onnx: box [B,64,2100] + cls [B,2,2100] (1600+400+100), Sigmoid /m/model.23/Sigmoid
# cfg: cfg/yolo11s_veh2c_320x320_b{2,4,8}_int8.cfg (chép từ vehdfls_320x320, đổi tên + node sigmoid); cùng make_calib như trên
./build_runs.sh yolo11s_veh2c_320x320_b8_int8 yolo11s_veh2c_320x320_b4_int8 yolo11s_veh2c_320x320_b2_int8   # 9-14 phút
python3 compare_quant.py model/veh2c_320x320_b8.onnx run_<cfg>/out_<cfg>/internal/<cfg>_quant
```

Engine: định dạng `yolo11_dfl_int8` (như coco6_det; decoder đi qua 3 lưới, A = 2100), không cần sửa engine.
`npu_cost.py` nhận định dạng theo từng variant: `--variant 320x320:veh2c:format=yolo11_dfl_int8,2=...,4=...,8=...`.

| 124 khung, conf 0.35, `--match cover` | vehdfls 320 (đang dùng) | veh2c 320 |
|---|---|---|
| recall FP32 so với coco6 | 0.702 (314/447) | **0.846** (378/447) |
| < 48 px / 48-96 / >= 96 | 4/29, 38/92, 272/326 (0.83) | 17/29, 63/92, 298/326 (0.91) |
| theo tập: kcn / traffic / vds / xe1 | 0.58 / 0.84 / 0.57 / 0.91 | 0.58 / 0.96 / 0.76 / 0.97 |
| hộp thêm (coco6 không có) | 260 | 427 (chủ yếu xe máy xa / đỗ mà coco6 bỏ sót) |
| cùng lớp | 0.997 | 0.995 |
| hộp giả > 25 % khung (hàng rào clip traffic) | 8 | 0 |
| cosine cixbuild b2 / b4 / b8 (box, cls) | 0.998/0.993, 0.991/0.978, 0.992/0.972 | 0.995/0.996, 0.994/0.997, 0.994/0.993 |
| INT8 khớp hộp FP32 b2 / b4 / b8 | 0.990 / 0.979 / 0.936 | 0.984 / 0.978 / 0.957 |
| IoU trung bình INT8-FP32 | 0.966-0.971 | 0.948-0.951 |
| file b2 / b4 / b8 | 8.1 / 8.6 / 9.6 MB | 10.7 / 11.2 / 12.3 MB |

Trên 191: `build-vehicledet/` (`weights/y11s_320_2c_best.pt`, `model/veh2c_*`, `release/yolo11s_veh2c_*`).

## 4. Đưa model mới lên box

1. Chép `.cix` vào `/var/lib/aibox/models/` trên box (chủ sở hữu `aibox`, quyền `0640`), hoặc đóng gói bằng
   `deploy/install.sh --models <thư mục>`.
2. Thêm/sửa mục trong `models/manifest.yaml` (`files` theo batch, `input`, `output.format`, `classes`, `stage`,
   `cost_ms`), deploy (`deploy/push-to-box.sh` + `install.sh`; install luôn thay manifest và sao lưu bản cũ).
3. Kiểm tra log runner: `engine models loaded=[...] failed=[]`.
4. Đo trên box với engine thật (runner dừng tạm) và so với FP32 trên cùng dữ liệu; đo tải NPU nhiều camera.

Một số đo đạc tham khảo (FullHD, 15 FPS phân tích, 1080p): 16 camera face 87 % NPU; 16 camera biển số 84 %;
16 camera face + biển số mỗi camera 89 %.

#### 3.6c Kích thước chạy trên box từ 2026-11-21 (quyết định của người dùng)

- `vehicle_det`: cùng trọng số `veh2c` (y11s_320_2c) nhưng xuất ở **640x384**. ONNX xuất trên PC dev bằng
  `uv run --python 3.12 --with ultralytics==8.4.98 --with onnx --with onnxruntime --with onnxslim python export_vehicle.py
  weights/y11s_320_2c_best.pt --height 384 --width 640 --batches 2 4 8 --tag veh2c` (191 không còn môi trường Python có
  ultralytics), hiệu chuẩn `make_calib.py` cùng 5 nguồn như 320 nhưng `--height 384 --width 640`, cfg
  `cfg/yolo11s_veh2c_640x384_b{2,4,8}_int8.cfg`. Cosine cixbuild box/cls b8 0.989/0.979, b4 0.991/0.994, b2 0.989/0.991.
  21.3 GFLOPs (4x bản 320). Tải pi6: 14 biển số + 2 mặt 20 fps = NPU 98 % (quá tải); 8 + 2 = 84 %.
- `head_det` (badgood): `export_head.py model/badgood_yolo11n_640.pt 320x320`, hiệu chuẩn 453 khung của coco6
  (`frames/` của build-yolo11n-coco6-dfl, cùng công thức calib_mix) ở 320x320, cfg `cfg/yolo11n_headdfl_320x320_b{2,4,8}_int8.cfg`.
  Cosine b8 0.997/0.995, b4 0.997/0.979, b2 0.995/0.991.
- Các model khác giữ: coco6 640x384, face_det 320, face_emb 112, plate_det 512, plate_ocr 256.
