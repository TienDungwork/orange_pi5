# Build model RKNN cho bản Orange Pi 5 (RK3588)

Các file `.rknn` trong `models/manifest.yaml` được tạo từ **chính các ONNX đã cắt trước bước giải mã DFL** của bản
pi6 (`models/build/*`, xem `models/build/README.md` để export lại ONNX từ trọng số gốc), chỉ đổi bước cuối: `cixbuild`
→ `rknn-toolkit2`.

| id | ONNX nguồn (máy 191, `pi-cix/`) | Lượng tử | Hiệu chuẩn | File trên box |
|---|---|---|---|---|
| coco6_det | `build-yolo11n-coco6-dfl/model/yolo11n_coco6dfl_640x384_b2.onnx` (đổi về batch 1) | INT8 | `calib_mix_rgb_640x384.npy` (453 khung, 7 camera) | `yolo11n_coco6dfl_640x384_b1_int8.rknn` |
| face_det | `build-yolov8n-face/model/yolov8n_face_dflraw_320_b1.onnx` | INT8 | `calib_facedet_320.npy` (190 vùng thân trên quanh mặt) | `yolov8n_face_dflraw_320_b1_int8.rknn` |
| face_emb | `build-arcface-b8/model/w600k_r50.onnx` | **FP16** | — | `arcface_w600k_r50_b1_fp16.rknn` |
| plate_det | `build-alpr/model/plate_512_b1.onnx` | INT8 | `calib2_plate_512.npy` (300) | `plate_512_b1_int8.rknn` |
| plate_det (type `plate_kpt`, pi5 manifest) | không convert lại: graph của ALPR pi5 `kpt_plate_320_i8.rknn` (yolo11n-pose 320; ONNX trên pi5 `~/hq-test/kpt/kpt320_rknn.onnx`) | INT8 | (của ALPR) | `kpt_plate_320_b1_int8.rknn` |
| plate_ocr | `build-alpr/model/digit_256_b1.onnx` | INT8 | `calib_digit_256.npy` (480) | `digit_256_b1_int8.rknn` |
| fire_smoke | `build-yolo11s-firesmoke/model/fsdfl_640x384_b1.onnx` | INT8 | `calib_fs_all_640x384.npy` (374 khung fs_test + fs_test_2) | `yolo11s_fsdfl_640x384_b1_int8.rknn` |

## Môi trường

- Máy x86 (đang dùng 191, thư mục `pi-cix/build-rknn/`), Python 3.10, **không cần GPU**:
  ```bash
  python3 -m venv venv && . venv/bin/activate
  pip install "setuptools<81" rknn-toolkit2==2.3.2 "onnx==1.16.1"
  ```
  - Phiên bản toolkit phải **khớp `librknnrt` trên box**:
    `strings /usr/lib/librknnrt.so | grep "librknnrt version"` → 2.3.2.
  - Phải dùng onnx 1.16, vì onnx ≥ 1.17 bỏ `onnx.mapping`.
  - Không cài `insightface` vào venv này: nó kéo numpy 2 và opencv 5, làm hỏng toolkit.
- Trên box chỉ cần `rknn-toolkit-lite2` (để chạy `parity.py`) và `/usr/lib/librknnrt.so`.

## Quy ước đầu vào

Engine luôn đưa **byte RGB thô (uint8, NHWC)**. Việc chuẩn hoá được "nướng" vào graph qua `mean`/`std`:

| Model | mean | std |
|---|---|---|
| detector (ONNX nhận giá trị [0,1]) | 0 | 255 |
| ArcFace (x-127.5)/127.5 | 127.5 | 127.5 |

`convert.py` bỏ lớp bọc NHWC→Transpose của ONNX pi6 (đầu vào RKNN là NCHW phía sau Transpose) và đổi batch theo
`--batch`. Mọi model dùng **batch 1**: RK3588 có 3 core NPU, engine chạy 3 context song song (mỗi core một context),
nên không cần batch lớn.

## Lệnh

```bash
B=/home/atin/project/trungtuyen/pi-cix; C="python src/build-rknn/convert.py"
# hiệu chuẩn: tạo lại bằng script của models/build (cùng letterbox / viền như lúc chạy)
python src/build/coco6_det/make_calib.py --source "data/calib_mix/ngon_*.jpg:60" ... --output datasets/calib_mix_rgb_640x384.npy
python src/build/face_det/make_facedet_calib.py ~/.insightface/models/buffalo_l/det_10g.onnx 320 datasets/calib_facedet_320.npy data/faceframes/*.jpg
(cd alpr && python ../src/build/plate/make_calib_alpr.py && python ../src/build/plate/make_calib_alpr2.py)   # cần samples/, ref/, onnx/

$C --out out/coco6_640x384_b1_i8.rknn --onnx $B/build-yolo11n-coco6-dfl/model/yolo11n_coco6dfl_640x384_b2.onnx --batch 1 \
   --calib datasets/calib_mix_rgb_640x384.npy
$C --out out/facedet_320_b1_i8.rknn --onnx $B/build-yolov8n-face/model/yolov8n_face_dflraw_320_b1.onnx --calib datasets/calib_facedet_320.npy
$C --out out/arcface_b1_fp16.rknn --onnx $B/build-arcface-b8/model/w600k_r50.onnx --quant fp16 --mean 127.5 --std 127.5
$C --out out/plate_512_b1_i8.rknn --onnx $B/build-alpr/model/plate_512_b1.onnx --calib alpr/datasets/calib2_plate_512.npy
$C --out out/digit_256_b1_i8.rknn --onnx $B/build-alpr/model/digit_256_b1.onnx --calib alpr/datasets/calib_digit_256.npy
python src/build/coco6_det/make_calib.py --source "data/fsframes/fs_test_0*.jpg:187" \
   --source "data/fsframes/fs_test_2_*.jpg:187" --output datasets/calib_fs_all_640x384.npy   # firesmoke/frames
$C --out out/fs_640x384_b1_i8all.rknn --onnx $B/build-yolo11s-firesmoke/model/fsdfl_640x384_b1.onnx \
   --calib datasets/calib_fs_all_640x384.npy --n 374
```

Mỗi model mất 1–3 phút trên CPU. **Không dùng `--algo mmse`**: với yolo11s ước tính khoảng 14 giờ.

## Kiểm chứng (bắt buộc trước khi đưa lên box)

```bash
# trên máy toolkit: đầu ra FP32 của chính ONNX đã chuyển
python src/build-rknn/parity.py ref out/X.rknn.src.onnx <calib.npy> unit|u8|arcface ref/X.npz
# trên box (NPU thật):
python3 parity.py run X.rknn X.npz      # cosine từng đầu ra + số điểm >= 0.3 trùng với FP32
```

Kết quả 2026-10-19 (24–48 mẫu ngoài tập hiệu chuẩn; "điểm ≥ 0.3 trùng" là số điểm cả FP32 lẫn NPU cùng vượt ngưỡng 0.3):

| Model | box cosine | điểm ≥ 0.3 trùng FP32 | ms / 1 core |
|---|---|---|---|
| coco6 | 0.997 | 1015 / 1049 | 17 |
| face_det | 0.997 (kps 0.992; sai số điểm mốc trung vị 0.75 px) | 256 / 262 | 7.3 |
| ArcFace FP16 | cosine vector 1.0000 (INT8 chỉ 0.954, nên không dùng) | — | 22 |
| plate | 0.989 | 169 / 170 | 18 |
| digit | 0.9998 | 1117 / 1135 | 3.7 |
| fire_smoke INT8 (160 khung hiệu chuẩn) | 0.997 | 95 / 136 (khói hụt) | 25 |

Thời gian đo bằng rknnlite trong Python, gồm cả chi phí I/O.

Sau đó chạy trên box với engine thật, dùng các bộ đánh giá giống pi6 (`D:\Work\ATIN\pi-cix\eval`, `firesmoke/`):

- **Biển số** (`traffic_4min.mp4`, 1080p): đọc đúng 18/24 xe có track (75 %), độ chính xác ký tự 93.4 %. Pi6: 74 % / 92 %.
- **Lửa/khói** (`fs_eval.mp4`, mọi khung, so FP32, conf 0.4):

  | Bản | box recall | box precision | giây có lửa (FP32 139) | giây có khói (FP32 33) |
  |---|---|---|---|---|
  | INT8, 160 khung | 0.863 | 0.968 | 135 trùng, 4 báo thừa | 18 |
  | **INT8, 374 khung (bản dùng)** | **0.878** | **0.969** | **136 trùng, 1 báo thừa** | **25** |
  | lai, P3 class FP16 | 0.534 | 0.426 | 136 trùng, 57 báo thừa | 13 |

  Bản lai (`--hybrid "/model.16/cv2/act/Mul_output_0>cls"`) khớp tốt trên tập mẫu hiệu chuẩn nhưng tệ trên video thật,
  và chậm gấp đôi (55 ms). **Không dùng.** Khói vẫn kém pi6 (94 %). Hướng cải thiện: thêm video có khói thật từ camera
  vào bộ hiệu chuẩn.

## Lưu ý engine

- RKNN trả về int8 với `real = (q - zp) * scale`. `engine/src/npu.cpp` đổi sang quy ước NOE
  (`scale' = 1/scale`, `zp' = -zp`), nên các decoder của pi6 giữ nguyên.
- Đầu ra float của model detect (nhánh FP16 khi lượng tử lai) được engine lượng tử lại thành uint8 ×255.
  Hiện không model nào cần.
- Công cụ gỡ lỗi trên box: `engine/tests/rknn_attrs.cpp` in thuộc tính tensor;
  `engine/tests/rknn_det_check.cpp` chạy một khung qua đúng `NpuNet` + decoder của engine, có chế độ 3 luồng song song.
