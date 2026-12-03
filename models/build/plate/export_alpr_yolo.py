#!/usr/bin/env python3
"""Export the pi5 YOLO11 P3/P4 detectors (plate_512, digit_256) for the CIX NPU.
Graph: input `images` float32 NHWC [B,S,S,3] RGB in [0,1] (cixbuild quantises it to UINT8 scale 255, so the
runtime feeds raw letterboxed RGB bytes) -> Transpose -> model ->
  box [B,64,A]  raw DFL logits: Concat over levels of cv2[i](x).view(B,64,-1), channel = side*16+bin (l,t,r,b)
  cls [B,nc,A]  Concat over levels of sigmoid(cv3[i](x)).view(B,nc,-1)
A = (S/8)^2 + (S/16)^2, stride-8 grid first, row-major. No DFL / NMS in graph.
Parity is checked against the pi5 split-head ONNX (onnx/<name>_rknn.onnx).
usage: export_alpr_yolo.py <weights.pt> <S> <B> <out.onnx> <rknn_ref.onnx>"""
import sys
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

pt, S, B, out, ref = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
# optional 6th arg: lower clip of the class logits before the sigmoid (e.g. -8 -> scores >= 3.4e-4). Narrows the INT8
# range of the cls conv output (background logits go down to about -40), so scores near the thresholds keep resolution.
CLIP = float(sys.argv[6]) if len(sys.argv) > 6 else None


def fwd(self, x):
    bs = x[0].shape[0]
    box = torch.cat([self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], 2)
    cls = torch.cat([(self.cv3[i](x[i]) if CLIP is None else self.cv3[i](x[i]).clamp(min=CLIP)).sigmoid().view(bs, self.nc, -1)
                     for i in range(self.nl)], 2)
    return box, cls


Detect.forward = fwd


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x.permute(0, 3, 1, 2))


model = YOLO(pt).model.float().eval()
for p in model.parameters():
    p.requires_grad = False
model.fuse()
w = Wrap(model).eval()
dummy = torch.rand(B, S, S, 3)
torch.onnx.export(w, dummy, out, opset_version=12, input_names=["images"], output_names=["box", "cls"],
                  do_constant_folding=True, dynamo=False)
try:
    import onnx, onnxsim
    m, ok = onnxsim.simplify(onnx.load(out)); assert ok; onnx.save(m, out)
except ImportError:
    pass
# parity vs the pi5 split-head ONNX (batch 1)
x = np.random.rand(B, S, S, 3).astype(np.float32)
box, cls = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"images": x})
r = ort.InferenceSession(ref, providers=["CPUExecutionProvider"])
npb = 3 if len(r.get_outputs()) == 6 else 2
o = r.run(None, {"images": x[:1].transpose(0, 3, 1, 2)})
rb = np.concatenate([o[k * npb].reshape(1, 64, -1) for k in range(2)], 2)
rc = np.concatenate([o[k * npb + 1].reshape(1, o[1].shape[1], -1) for k in range(2)], 2)
print(f"OK clip={CLIP} {out}: box {box.shape} cls {cls.shape} range box [{box.min():.2f},{box.max():.2f}] "
      f"parity vs pi5 onnx: box {np.abs(box[:1] - rb).max():.1e} cls {np.abs(cls[:1] - rc).max():.1e}")
