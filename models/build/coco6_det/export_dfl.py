#!/usr/bin/env python3
"""coco6 detector with the DFL decode removed from the graph (two outputs, everything INT8 on the NPU).

Starts from model/yolo11n_coco6_640x384_b{B}.onnx (export_coco6.py: NHWC float input in [0,1], class head pruned
to COCO ids 0,1,2,3,5,7 in that order) and re-points the graph outputs:
  * box [B, 64, A]: raw DFL logits = /model.23/Concat (cv2.{0,1,2} reshaped to [B,64,-1] and concatenated),
                    channel c = side*16 + bin, side order l, t, r, b (ultralytics DFL view(b, 4, 16, a)).
  * cls [B, 6, A]:  /model.23/Sigmoid (class scores after sigmoid, 0..1).
Anchor order: stride 8 grid (H/8 x W/8, row-major y then x), then stride 16, then stride 32.
Everything after these tensors (DFL softmax/conv, dist2bbox, final concat) is dropped.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def rewrite(src: Path, dst: Path, h: int, w: int, batch: int, nc: int) -> None:
    model = onnx.load(src)
    g = model.graph
    a = (h // 8) * (w // 8) + (h // 16) * (w // 16) + (h // 32) * (w // 32)
    ren = {"/model.23/Concat_output_0": "box", "/model.23/Sigmoid_output_0": "cls"}
    for n in g.node:
        for i, o in enumerate(n.output):
            if o in ren:
                n.output[i] = ren[o]
        for i, x in enumerate(n.input):
            if x in ren:
                n.input[i] = ren[x]
    # prune nodes not needed for box/cls
    prod = {o: n for n in g.node for o in n.output}
    need, stack = set(), ["box", "cls"]
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or id(n) in need:
            continue
        need.add(id(n))
        stack.extend(n.input)
    keep = [n for n in g.node if id(n) in need]
    del g.node[:]
    g.node.extend(keep)
    used = {i for n in g.node for i in n.input}
    inits = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(inits)
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("box", TensorProto.FLOAT, [batch, 64, a]),
                     helper.make_tensor_value_info("cls", TensorProto.FLOAT, [batch, nc, a])])
    del g.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, dst)

    # Parity: decode box/cls exactly as the engine will and compare with the production-format graph (src).
    x = np.random.rand(batch, h, w, 3).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    box, cls = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"]).run(None, {"images": x})
    assert box.shape == (batch, 64, a) and cls.shape == (batch, nc, a), (box.shape, cls.shape)
    xyxy = decode(box, h, w)
    cxcywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2 / w, (xyxy[:, 1] + xyxy[:, 3]) / 2 / h,
                       (xyxy[:, 2] - xyxy[:, 0]) / w, (xyxy[:, 3] - xyxy[:, 1]) / h], 1)
    d_box = np.abs(cxcywh - ref[:, :4]).max()
    d_cls = np.abs(cls - ref[:, 4:]).max()
    assert d_box < 1e-4 and d_cls < 1e-5, (d_box, d_cls)
    print(f"OK {dst.name}: box {list(box.shape)} [{box.min():.2f},{box.max():.2f}] cls {list(cls.shape)} "
          f"parity box {d_box:.1e} cls {d_cls:.1e}")


def anchors(h: int, w: int):
    """(cx, cy, stride) per anchor in input pixels, ordered stride 8, 16, 32, row-major y then x."""
    out = []
    for s in (8, 16, 32):
        gy, gx = np.mgrid[:h // s, :w // s]
        out.append(np.stack([(gx.ravel() + 0.5) * s, (gy.ravel() + 0.5) * s, np.full(gx.size, s)], 1))
    return np.concatenate(out).astype(np.float32)


def decode(box: np.ndarray, h: int, w: int) -> np.ndarray:
    """box logits [B,64,A] -> xyxy [B,4,A] in input pixels (softmax per side over 16 bins, expectation)."""
    b, _, a = box.shape
    z = box.reshape(b, 4, 16, a).astype(np.float64)
    z = np.exp(z - z.max(2, keepdims=True))
    dist = (z * np.arange(16).reshape(1, 1, 16, 1)).sum(2) / z.sum(2)  # [B,4,A] l,t,r,b in stride units
    anc = anchors(h, w)
    cx, cy, s = anc[:, 0], anc[:, 1], anc[:, 2]
    return np.stack([cx - dist[:, 0] * s, cy - dist[:, 1] * s, cx + dist[:, 2] * s, cy + dist[:, 3] * s], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--nc", type=int, default=6)
    a = ap.parse_args()
    for b in a.batches:
        tag = f"{a.width}x{a.height}_b{b}"
        rewrite(Path(f"model/yolo11n_coco6_{tag}.onnx"), Path(f"model/yolo11n_coco6dfl_{tag}.onnx"),
                a.height, a.width, b, a.nc)
