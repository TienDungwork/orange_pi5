#!/usr/bin/env python3
"""Like export_rewrite.py, but keeps a subset of COCO classes instead of pruning to person only.

Default subset ("coco6"): person(0), bicycle(1), car(2), motorcycle(3), bus(5), truck(7), in that order.
Rewrite (inside the graph):
  * input `images` float32 NHWC [B,H,W,3] RGB in [0,1] (cixbuild quantizes to UINT8 scale 255) -> Transpose to NCHW.
  * class head cv3.{0,1,2}.2 Conv keeps only the selected class rows (weights + bias); class reshape -> [B,C,-1].
  * box decode stride constant replaced by stride / [W,H,W,H] -> boxes normalized to [0,1].
  * output `det_output` [B,4+C,A] = cx,cy,w,h (normalized) + C sigmoid scores, all in [0,1] (one INT8 scale).
No NMS in graph. A = H/8*W/8 + H/16*W/16 + H/32*W/32.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from export_rewrite import export

COCO6 = [0, 1, 2, 3, 5, 7]


def rewrite(src: Path, dst: Path, h: int, w: int, batch: int, keep_cls: list) -> None:
    model = onnx.load(src)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    anchors = (h // 8) * (w // 8) + (h // 16) * (w // 16) + (h // 32) * (w // 32)
    nc = len(keep_cls)
    idx = np.asarray(keep_cls, np.int64)

    # 1) NHWC input.
    old_in = g.input[0].name
    for node in g.node:
        for i, name in enumerate(node.input):
            if name == old_in:
                node.input[i] = "images_nchw"
    g.node.insert(0, helper.make_node("Transpose", ["images"], ["images_nchw"],
                                      name="input_nhwc_to_nchw", perm=[0, 3, 1, 2]))

    # 2) Keep selected class rows of the class head.
    for k in range(3):
        conv = next(n for n in g.node if n.name == f"/model.23/cv3.{k}/cv3.{k}.2/Conv")
        for j in (1, 2):  # weight, bias
            t = inits[conv.input[j]]
            arr = numpy_helper.to_array(t)[idx].copy()
            t.CopyFrom(numpy_helper.from_array(arr, t.name))
    for node in g.node:
        if node.name in ("/model.23/Reshape_3", "/model.23/Reshape_4", "/model.23/Reshape_5"):
            node.input[1] = "sel_cls_shape"
    g.initializer.append(numpy_helper.from_array(np.asarray([batch, nc, -1], np.int64), "sel_cls_shape"))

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

    # 4) Output = Concat_3 (normalized boxes, selected class scores).
    concat3 = next(n for n in g.node if n.name == "/model.23/Concat_3")
    concat3.output[0] = "det_output"
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("images", TensorProto.FLOAT, [batch, h, w, 3])])
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("det_output", TensorProto.FLOAT, [batch, 4 + nc, anchors])])
    del g.value_info[:]
    used = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    onnx.checker.check_model(model)
    onnx.save(model, dst)

    # Parity vs original: boxes * [W,H,W,H] and the selected class scores must match.
    x = np.random.rand(batch, h, w, 3).astype(np.float32)
    full = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(
        None, {old_in: x.transpose(0, 3, 1, 2)})[0]
    ref = np.concatenate([full[:, :4], full[:, 4 + idx]], axis=1)
    out = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    assert out.shape == (batch, 4 + nc, anchors), out.shape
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
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--classes", type=int, nargs="+", default=COCO6, help="COCO class ids to keep, output order")
    ap.add_argument("--tag", default="coco6")
    a = ap.parse_args()
    for b in a.batches:
        tag = f"{a.width}x{a.height}_b{b}"
        coco = Path(f"model/{a.weights.stem}_coco_{tag}.onnx")
        if not coco.exists():
            export(a.weights, a.height, a.width, b, coco)
        rewrite(coco, Path(f"model/{a.weights.stem}_{a.tag}_{tag}.onnx"), a.height, a.width, b, a.classes)
