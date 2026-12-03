#!/usr/bin/env python3
"""Head detector "badgood" YOLO11n (2 classes in model order: 0 bad, 1 good; the pi5 face pipeline's model, trained at
640 by huyquang: badgood_yolo11n_640.pt) -> NPU ONNX, same graph cut as coco6_det / fire_smoke:
  1. ultralytics export (NCHW, 640x384, batch B)                      -> model/head_raw_640x384_b{B}.onnx
  2. NHWC float input [0,1] + normalised boxes (export_coco6.rewrite) -> model/head_640x384_b{B}.onnx
  3. outputs re-pointed before the DFL decode (export_dfl.rewrite)    -> model/headdfl_640x384_b{B}.onnx
     box [B,64,5040] raw DFL logits + cls [B,2,5040] sigmoid; parity vs step 2 is asserted.
640x384 (not the pi5's 320x320 square): far heads keep their pixels on 16:9 cameras, same NPU cost as coco6.
  python export_head.py model/badgood_yolo11n_640.pt [WxH]      (2026-11-21 box: 320x320)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coco6_det"))
import export_coco6  # noqa: E402
import export_dfl  # noqa: E402

weights = Path(sys.argv[1] if len(sys.argv) > 1 else "model/badgood_yolo11n_640.pt")
# input size: argv[2] = WxH (default 640x384; the box runs 320x320 since 2026-11-21)
W, H = map(int, (sys.argv[2] if len(sys.argv) > 2 else "640x384").split("x"))
for b in (2, 4, 8):
    tag = f"{W}x{H}_b{b}"
    raw = Path(f"model/head_raw_{tag}.onnx")
    if not raw.exists():
        export_coco6.export(weights, H, W, b, raw)
    nhwc = Path(f"model/head_{tag}.onnx")
    export_coco6.rewrite(raw, nhwc, H, W, b, [0, 1])  # both classes, model order (bad, good)
    export_dfl.rewrite(nhwc, Path(f"model/headdfl_{tag}.onnx"), H, W, b, 2)
