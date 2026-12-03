#!/usr/bin/env python3
"""Fire/smoke YOLO11s (2 classes: fire, smoke) -> NPU ONNX, same graph cut as coco6_det:
  1. ultralytics export (NCHW, 640x384, batch B)                      -> model/fs_raw_640x384_b{B}.onnx
  2. NHWC float input [0,1] + normalised boxes (export_coco6.rewrite) -> model/fs_640x384_b{B}.onnx
  3. outputs re-pointed before the DFL decode (export_dfl.rewrite)    -> model/fsdfl_640x384_b{B}.onnx
     box [B,64,5040] raw DFL logits + cls [B,2,5040] sigmoid; parity vs step 2 is asserted.
Run from this directory (needs ultralytics, onnx, onnxruntime; CPU is fine):
  python export_fs.py model/best_fs_yolo11s_08122025.pt"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coco6_det"))
import export_coco6  # noqa: E402
import export_dfl  # noqa: E402

weights = Path(sys.argv[1] if len(sys.argv) > 1 else "model/best_fs_yolo11s_08122025.pt")
H, W = 384, 640
for b in (1, 4, 8):
    tag = f"{W}x{H}_b{b}"
    raw = Path(f"model/fs_raw_{tag}.onnx")
    if not raw.exists():
        export_coco6.export(weights, H, W, b, raw)
    nhwc = Path(f"model/fs_{tag}.onnx")
    export_coco6.rewrite(raw, nhwc, H, W, b, [0, 1])  # both classes, in model order (fire, smoke)
    export_dfl.rewrite(nhwc, Path(f"model/fsdfl_{tag}.onnx"), H, W, b, 2)
