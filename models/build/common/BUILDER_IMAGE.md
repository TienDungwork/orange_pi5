# Hướng dẫn build model CIX trên x86_64

> Contract bắt buộc để model chạy với runtime `/home/orangepi/tuyen/det-head-face-8cam`:
> xem [MODEL_CONVERSION_FOR_DET_HEAD_FACE_8CAM.md](MODEL_CONVERSION_FOR_DET_HEAD_FACE_8CAM.md).
> Tài liệu đó mô tả output YOLO11/YOLOv5, preprocessing, calibration, parity và
> cách cài model lên Pi; nội dung này là phần chi tiết phải đọc trước khi build.

Quy trình tái tạo image và convert ONNX → CIX. Image đã nhúng CIX/NOE SDK,
CixBuilder và AIPU simulator; không cần mount SDK từ máy ngoài. SDK có điều
kiện cấp phép, vì vậy chỉ chia sẻ image trong phạm vi được phép.

## 1. Chuẩn bị

Yêu cầu máy x86_64 có Docker và WSL/Linux:

```bash
docker version
uname -m
cd /mnt/d/Work/ATIN/pi-cix/convert-model-x86-64
```

SDK source phải tồn tại ở cả dạng archive và thư mục giải nén:

```text
cix_noe_sdk_25_q3_release.tar.gz
cix_noe_sdk_25_q3_release/
```

Archive đang dùng có SHA-256:

```text
ab35aa0141f9354debea286d2e31ad9a46ffe8d9870f5a0128c4c93b8ef013a1
```

Tải lại nếu cần:

```bash
wget -O cix_noe_sdk_25_q3_release.tar.gz \
  https://dl.radxa.com/orion/common/cix_noe_sdk_25_q3_release.tar.gz
sha256sum cix_noe_sdk_25_q3_release.tar.gz
tar -xzf cix_noe_sdk_25_q3_release.tar.gz
```

## 2. Build và kiểm tra image

```bash
docker build --platform linux/amd64 \
  -t tuyennt268/cix-builder:ubuntu22.04-x86_64-cix .

docker run --rm --platform linux/amd64 \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  bash -lc 'cixbuild -v && \
    test -f /opt/cix-sdk/CixBuilder-6.1.3407.2-cp310-none-linux_x86_64.whl && \
    test -f /opt/cix-venv/lib/python3.10/site-packages/AIPUBuilder/simulator-lib/libaipu_simulator_x2.so'
```

## 3. Chuẩn bị project model

Project tối thiểu:

```text
project/
├── model/model.onnx
├── datasets/calibration.npy
└── cfg/model.cfg
```

Calibration phải đúng layout, dtype và range của graph (ví dụ NHWC float32,
RGB/RGBA, range `[0,1]`).

Build project bằng mount:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/../det-head:/workspace/project" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  /opt/cix-image/scripts/build-cix.sh \
  /workspace/project /workspace/project/cfg/model.cfg
```

Mở shell debug:

```bash
docker run --rm -it --platform linux/amd64 \
  -v "$PWD/../det-head:/workspace/project" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix shell
```

## 4. Build model bad/good B4

Project tham chiếu nằm trong `build-badgood/`, gồm config, ONNX RGBA và
calibration. Build vào output riêng, không ghi đè model production:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/build-badgood:/workspace" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  bash -lc 'cd /workspace && rm -rf out_raw_b4 && \
    rm -f badgood_v5_raw_rgba_b4.cix && cixbuild config.cfg'
```

Log phải kết thúc bằng `build success.......` và `Total errors: 0`.

## 4b. Build model bad/good B8

Export ONNX raw RGBA batch-8 rồi build (cùng calibration NHWC RGBA):

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/build-badgood:/workspace" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  bash -lc 'cd /workspace && \
    python rewrite_badgood_raw_rgba_b8.py \
      --source model/badgood_v5.onnx \
      --output model/badgood_v5_raw_rgba_b8.onnx && \
    rm -rf out_raw_b8 && rm -f badgood_v5_raw_rgba_b8.cix && \
    cixbuild config_b8.cfg'
```

Input `[8,640,640,4]` → output `[8,25200,7]`. Log phải kết thúc bằng
`build success.......` và `Total errors: 0`.

## 4c. Build bad/good B8 với calib RTSP

Tạo calib letterbox (black pad, giống `videoconvertscale add-borders=true`)
từ `calibration_rtsp_20260827/` — 7 cam × 48 frame = 336. Dataset có thể
nhiều frame; `calibration_batch_size` phải bằng batch model (=8), optimizer
chạy 336/8 = 42 minibatch. Không đặt `calibration_batch_size=336` (OOM).

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/build-badgood:/workspace" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  bash -lc 'cd /workspace && \
    python make_calib_rtsp.py \
      --source calibration_rtsp_20260827 \
      --output datasets/calibration_rtsp_20260827_rgba_nhwc.npy \
      --per-cam 48 && \
    rm -rf out_raw_b8_rtspcalib && \
    rm -f badgood_v5_raw_rgba_b8_rtspcalib_20260827.cix && \
    cixbuild config_b8_rtspcalib.cfg'
```

Output: `badgood_v5_raw_rgba_b8_rtspcalib_20260827.cix`.

## 5. Kiểm thử và checksum

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/build-badgood:/workspace" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  python /workspace/test_onnx.py

sha256sum build-badgood/*.cix
ls -lh build-badgood/*.cix
```

Trước khi thay model trên Pi phải kiểm tra input/output size, dtype, output
finite, detection count và bbox IoU giữa ONNX/CIX. Luôn chép sang tên mới và
giữ bản cũ để rollback.

## 8. Build YOLO11s person RGBA (B1/B2/B4/B8)

Workspace: `build-yolo11s-person/`. Contract khớp Mali/det-head RGBA:

- input UINT8 NHWC `[N,640,640,4]`
- output FP16 `[N,5,8400]` (`xywh` + COCO person score)
- calib letterbox black-pad, `calibration_batch_size = N` (không đặt = số frame)

```bash
cd build-yolo11s-person
# export + rewrite ONNX (đã có script)
# python rewrite_yolo11s_person_rgba.py --source model/yolo11s_coco_bN.onnx \
#   --output model/yolo11s_person_rgba_bN.onnx --batch N

docker run --rm --platform linux/amd64 \
  -v "$PWD/build-yolo11s-person:/workspace" \
  -v "$PWD/build-badgood/calibration_rtsp_20260827:/calib:ro" \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  bash -lc 'cd /workspace && \
    python make_calib_rtsp.py --source /calib \
      --output datasets/calibration_rtsp_20260827_rgba_nhwc.npy \
      --per-cam 48 --channels 4 && \
    for b in 1 2 4 8; do cixbuild cfg/yolo11s_person_rgba_b${b}_rtspcalib.cfg; done'
```

Artifacts: `yolo11s_person_rgba_b{1,2,4,8}_rtspcalib_20260827.cix`.

```bash
docker save tuyennt268/cix-builder:ubuntu22.04-x86_64-cix \
  -o cix-builder-ubuntu22.04-x86_64-cix.tar
sha256sum cix-builder-ubuntu22.04-x86_64-cix.tar
```

Nạp trên máy khác:

```bash
docker load -i cix-builder-ubuntu22.04-x86_64-cix.tar
docker run --rm --platform linux/amd64 \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix cixbuild -v
```

## 7. Push Docker Hub

```bash
docker login
docker tag atin/cix-builder:ubuntu22.04-x86_64-cix \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix
docker push tuyennt268/cix-builder:ubuntu22.04-x86_64-cix
docker pull --platform linux/amd64 \
  tuyennt268/cix-builder:ubuntu22.04-x86_64-cix
```
