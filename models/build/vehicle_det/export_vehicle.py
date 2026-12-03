#!/usr/bin/env python3
"""Vehicle detector of the pi5 ALPR (huyquang, 2026-07: YOLO11s-P3P4, 2 classes in model order 0 car, 1 motorbike,
trained at 320 on vehicle_10k, weights best_veh_p3p4_320.pt; on the pi5 it is veh_320_i8.rknn) -> NPU ONNX.

Same graph cut as coco6_det / head_det. The pi5 model has only the stride 8 and 16 levels (P5 head removed); a
standard 3-level YOLO11 (strides 8/16/32, e.g. ATIN's y11s_320_2c retrain from yolo11s.pt, 2026-10-28) is detected
from the Detect head and exported the same way:
  input  `images` float32 NHWC [B,H,W,3] RGB in [0,1] (cixbuild quantises it to UINT8 scale 255, so the runtime feeds
         raw letterboxed RGB bytes) -> Transpose -> model ->
  box [B,64,A]  raw DFL logits, Concat over levels of cv2[i](x).view(B,64,-1), channel = side*16+bin (l,t,r,b)
  cls [B,2,A]   one Sigmoid over the concatenated class logits (one node -> one `extrema` entry in the cfg)
  A = H/8*W/8 + H/16*W/16 [+ H/32*W/32] (stride 8 grid first, row-major). No DFL / NMS in the graph.
  Engine output format: yolo11_dfl_p34 for the 2-level model, yolo11_dfl_int8 (like coco6_det) for 3 levels.
Class order must be 0 car, 1 motorbike (the box's vehicle_det classes). --class-order NAME... gives the output order
(e.g. --class-order car motorbike for a checkpoint trained as 0 motorbike, 1 car): the output channels of the last
class conv of every level are permuted, so the graph has no extra ops. y11s_320_2c is already 0 car, 1 motorbike.
Parity: the CPU decode of box/cls (as the engine does it) is checked against ultralytics' own decoded output.

C2f/C3k2 use forward_split (static Split), as ultralytics' own Exporter does. The plain chunk() forward exported
through torch.onnx gave Shape/Gather/Div + 2 Slice per C3k2; cixbuild maps those to TPC Crop ops with
NCHWC32(T8) LayoutConvertors around every C3k2 (264 vs 72 in the fire_smoke YOLO11s build, feature-map DDR traffic
397 vs 279 MB per b4 call) -> 7.7 ms/frame at 640x384 where fire_smoke (more FLOPs) is 5.2 (models/build/README §3.6).

  python export_vehicle.py best_veh_p3p4_320.pt [--height 384 --width 640 --batches 2 4 8] [--chunk] [--tag NAME]
  -> model/vehdfls_{W}x{H}_b{B}.onnx (static Split; --chunk: old graph model/vehdfl_*; --tag: model/NAME_{W}x{H}_b{B})
  python export_vehicle.py weights/y11s_320_2c_best.pt --height 320 --width 320 --batches 1 2 4 8 --tag veh2c"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import C2f
from ultralytics.nn.modules.head import Detect


def anchors(h: int, w: int, strides=(8, 16)):
    """(cx, cy, stride) per anchor in input pixels, ordered by stride, row-major y then x."""
    out = []
    for s in strides:
        gy, gx = np.mgrid[:h // s, :w // s]
        out.append(np.stack([(gx.ravel() + 0.5) * s, (gy.ravel() + 0.5) * s, np.full(gx.size, s)], 1))
    return np.concatenate(out).astype(np.float32)


def decode(box: np.ndarray, h: int, w: int, strides=(8, 16)) -> np.ndarray:
    """box logits [B,64,A] -> xyxy [B,4,A] in input pixels (softmax per side over 16 bins, expectation)."""
    b, _, a = box.shape
    z = box.reshape(b, 4, 16, a).astype(np.float64)
    z = np.exp(z - z.max(2, keepdims=True))
    dist = (z * np.arange(16).reshape(1, 1, 16, 1)).sum(2) / z.sum(2)
    anc = anchors(h, w, strides)
    cx, cy, s = anc[:, 0], anc[:, 1], anc[:, 2]
    return np.stack([cx - dist[:, 0] * s, cy - dist[:, 1] * s, cx + dist[:, 2] * s, cy + dist[:, 3] * s], 1)


def cut_forward(self, x):
    bs = x[0].shape[0]
    box = torch.cat([self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], 2)
    cls = torch.cat([self.cv3[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], 2).sigmoid()
    return box, cls


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x.permute(0, 3, 1, 2))


def export(weights: Path, h: int, w: int, batch: int, out: Path, split: bool = True, order=None) -> None:
    yolo = YOLO(str(weights))
    model = yolo.model.float().eval()
    for p in model.parameters():
        p.requires_grad = False
    model.fuse()
    if split:
        for m in model.modules():
            if isinstance(m, C2f):  # incl. C3k2: static Split instead of chunk() -> Slice
                m.forward = m.forward_split
    det = model.model[-1]
    assert isinstance(det, Detect) and det.nl in (2, 3) and det.reg_max == 16, (type(det), det.nl)
    assert not getattr(det, "end2end", False), "end2end (one2one) head: not this graph cut"
    strides = tuple(int(s) for s in det.stride)
    assert strides in ((8, 16), (8, 16, 32)), strides
    names = [yolo.names[i] for i in range(det.nc)]
    perm = [names.index(n) for n in order] if order else list(range(det.nc))
    assert sorted(perm) == list(range(det.nc)), (order, names)
    x = torch.rand(batch, h, w, 3)
    with torch.no_grad():
        ref = model(x.permute(0, 3, 1, 2))
        ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()  # [B, 4+nc, A] xywh px + scores
        if perm != list(range(det.nc)):  # reorder the output channels of each level's last class conv (no extra ops)
            for seq in det.cv3:
                conv = seq[-1]
                assert isinstance(conv, torch.nn.Conv2d) and conv.out_channels == det.nc, conv
                conv.weight.copy_(conv.weight[perm]); conv.bias.copy_(conv.bias[perm])
    orig = Detect.forward
    Detect.forward = cut_forward
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(Wrap(model).eval(), x, str(out), opset_version=12, input_names=["images"],
                          output_names=["box", "cls"], do_constant_folding=True, dynamo=False)
    finally:
        Detect.forward = orig
    a = sum((h // s) * (w // s) for s in strides)
    box, cls = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
    assert box.shape == (batch, 64, a) and cls.shape == (batch, det.nc, a), (box.shape, cls.shape)
    xyxy = decode(box, h, w, strides)
    xywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                     xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1)
    d_box = np.abs(xywh - ref[:, :4]).max()
    d_cls = np.abs(cls - ref[:, 4:][:, perm]).max()
    assert d_box < 1e-2 and d_cls < 1e-4, (d_box, d_cls)
    nodes = __import__("onnx").load(str(out)).graph.node
    sig = [n.name for n in nodes if n.op_type == "Sigmoid" and "/act/" not in n.name]
    ops = {t: sum(n.op_type == t for n in nodes) for t in ("Split", "Slice", "Shape")}
    print(f"OK {out}: box {list(box.shape)} [{box.min():.2f},{box.max():.2f}] cls {list(cls.shape)} "
          f"parity vs ultralytics: box {d_box:.1e} px, cls {d_cls:.1e}; strides {strides} "
          f"(engine format {'yolo11_dfl_p34' if len(strides) == 2 else 'yolo11_dfl_int8'}); classes {names} -> "
          f"output {[names[c] for c in perm]}; cls sigmoid node {sig}; ops {ops}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--chunk", action="store_true", help="old graph (chunk -> Slice), as the first 640x384 build")
    ap.add_argument("--tag", help="ONNX name prefix (default vehdfls, --chunk: vehdfl)")
    ap.add_argument("--class-order", nargs="+", help="checkpoint class names in output channel order "
                    "(the box expects: car motorbike); default = checkpoint order")
    a = ap.parse_args()
    tag = a.tag or ("vehdfl" if a.chunk else "vehdfls")
    for b in a.batches:
        export(a.weights, a.height, a.width, b, Path(f"model/{tag}_{a.width}x{a.height}_b{b}.onnx"), split=not a.chunk,
               order=a.class_order)
