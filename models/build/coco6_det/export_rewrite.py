#!/usr/bin/env python3
"""Export original Ultralytics yolo11n.pt and rewrite it into an INT8-friendly person-only graph for the CIX NPU.

Rewrite (all inside the graph, no extra runtime cost):
  * input  `images` float32 NHWC [B,H,W,3] RGB in [0,1] (cixbuild quantizes it to UINT8 scale 255,
    so the runtime feeds raw RGB bytes) -> Transpose to NCHW.
  * class head cv3.{0,1,2}.2 Conv pruned from 80 COCO classes to class 0 (person): less NPU work and the
    sigmoid output is one channel.
  * box decode stride constant replaced by stride / [W,H,W,H] so boxes come out normalized to [0,1].
  * output `person_output` [B,5,A] = cx,cy,w,h (normalized) + person score; every channel in [0,1], so a
    single per-tensor INT8 scale keeps both boxes and scores (Ultralytics' raw output mixes 0..640 boxes with
    0..1 scores and the scores collapse to 0 under INT8).
No NMS in graph. A = H/8*W/8 + H/16*W/16 + H/32*W/32.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def export(weights: Path, h: int, w: int, batch: int, out: Path) -> Path:
    from ultralytics import YOLO
    path = YOLO(str(weights)).export(format="onnx", imgsz=(h, w), batch=batch, opset=12,
                                     simplify=True, dynamic=False, nms=False, half=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, out)
    return out


def rewrite(src: Path, dst: Path, h: int, w: int, batch: int) -> None:
    model = onnx.load(src)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    anchors = (h // 8) * (w // 8) + (h // 16) * (w // 16) + (h // 32) * (w // 32)

    # 1) NHWC input.
    old_in = g.input[0].name
    for node in g.node:
        for i, name in enumerate(node.input):
            if name == old_in:
                node.input[i] = "images_nchw"
    g.node.insert(0, helper.make_node("Transpose", ["images"], ["images_nchw"],
                                      name="input_nhwc_to_nchw", perm=[0, 3, 1, 2]))

    # 2) Prune class head to person (class 0).
    for k in range(3):
        conv = next(n for n in g.node if n.name == f"/model.23/cv3.{k}/cv3.{k}.2/Conv")
        for idx in (1, 2):  # weight, bias
            t = inits[conv.input[idx]]
            arr = numpy_helper.to_array(t)[:1].copy()
            t.CopyFrom(numpy_helper.from_array(arr, t.name))
    for node in g.node:
        if node.name in ("/model.23/Reshape_3", "/model.23/Reshape_4", "/model.23/Reshape_5"):
            node.input[1] = "person_cls_shape"
    g.initializer.append(numpy_helper.from_array(np.asarray([batch, 1, -1], np.int64), "person_cls_shape"))

    # 3) Normalize boxes: stride [1,A] -> stride / [W,H,W,H] as [1,4,A].
    mul2 = next(n for n in g.node if n.name == "/model.23/Mul_2")
    stride_name = mul2.input[1]
    if stride_name in inits:
        stride = numpy_helper.to_array(inits[stride_name])
    else:
        const = prod[stride_name]
        stride = numpy_helper.to_array(next(a.t for a in const.attribute if a.name == "value"))
    norm = (stride.reshape(1, 1, -1) / np.asarray([w, h, w, h], np.float32).reshape(1, 4, 1)).astype(np.float32)
    g.initializer.append(numpy_helper.from_array(norm, "box_stride_norm"))
    mul2.input[1] = "box_stride_norm"

    # 4) Output = Concat_3 (normalized boxes, person score).
    concat3 = next(n for n in g.node if n.name == "/model.23/Concat_3")
    concat3.output[0] = "person_output"
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("images", TensorProto.FLOAT, [batch, h, w, 3])])
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("person_output", TensorProto.FLOAT, [batch, 5, anchors])])
    del g.value_info[:]
    used = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    onnx.checker.check_model(model)
    onnx.save(model, dst)

    # Parity vs original: boxes * [W,H,W,H] and class-0 score must match.
    x = np.random.rand(batch, h, w, 3).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(
        None, {old_in: x.transpose(0, 3, 1, 2)})[0][:, :5]
    out = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    assert out.shape == (batch, 5, anchors), out.shape
    den = out.copy()
    den[:, :4] *= np.asarray([w, h, w, h], np.float32).reshape(1, 4, 1)
    d = np.abs(den - ref).max()
    assert d < 1e-2, d
    print(f"OK {dst.name}: in [{batch},{h},{w},3] out {list(out.shape)} range [{out.min():.3f},{out.max():.3f}] "
          f"parity max|d|={d:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    a = ap.parse_args()
    for b in a.batches:
        tag = f"{a.width}x{a.height}_b{b}"
        coco = Path(f"model/{a.weights.stem}_coco_{tag}.onnx")
        if not coco.exists():
            export(a.weights, a.height, a.width, b, coco)
        rewrite(coco, Path(f"model/{a.weights.stem}_p1_{tag}.onnx"), a.height, a.width, b)
