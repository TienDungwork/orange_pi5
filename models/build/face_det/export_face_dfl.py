#!/usr/bin/env python3
"""yolov8n-face p2 (320) without the in-graph DFL/box decode. Built from model/yolov8n_face_p2_320_b{B}.onnx
(cleaned head, NHWC float input [0,1]). New outputs (the old face_output tail is dropped):
  box   [B,64,A]  raw DFL logits = Concat(Reshape(cv2.k.2 conv, [B,64,-1])), channel side*16+bin, side l,t,r,b
  score [B,1,A]   Sigmoid(Concat(Reshape(cv3.k.2 conv, [B,1,-1])))
  kps   [B,15,A]  variant "dec": keypoints decoded as in production (k*3+0/1 = x/y normalised to [0,1] of the
                  320 input, k*3+2 = sigmoid visibility);
                  variant "raw": k*3+0/1 = raw conv outputs, k*3+2 = sigmoid visibility; decode
                  x_px = (2*raw_x + gx) * s, y_px = (2*raw_y + gy) * s (gx, gy = integer grid cell, s = stride).
Anchors: stride 8 (40x40), 16 (20x20), 32 (10x10), row-major y then x; centre (gx+0.5)*s.
usage: export_face_dfl.py dec|raw B"""
import sys
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

V, B = sys.argv[1], int(sys.argv[2])
S, A = 320, 2100
src = f"model/yolov8n_face_p2_320_b{B}.onnx"
dst = f"model/yolov8n_face_dfl{V}_320_b{B}.onnx"
m = onnx.load(src); g = m.graph
P = "/m/model.22/"
new, inits = [], [numpy_helper.from_array(np.asarray([B, 64, -1], np.int64), "sh64"),
                  numpy_helper.from_array(np.asarray([B, 1, -1], np.int64), "sh1")]
for k in range(3):
    new.append(helper.make_node("Reshape", [f"{P}cv2.{k}/cv2.{k}.2/Conv_output_0", "sh64"], [f"box_l{k}"], name=f"box_reshape{k}"))
    new.append(helper.make_node("Reshape", [f"{P}cv3.{k}/cv3.{k}.2/Conv_output_0", "sh1"], [f"cls_l{k}"], name=f"cls_reshape{k}"))
new += [helper.make_node("Concat", ["box_l0", "box_l1", "box_l2"], ["box"], name="box_concat", axis=2),
        helper.make_node("Concat", ["cls_l0", "cls_l1", "cls_l2"], ["cls_logit"], name="cls_concat", axis=2),
        helper.make_node("Sigmoid", ["cls_logit"], ["score"], name="score_sigmoid")]
if V == "dec":
    kps_src = "kpt_dec"
else:  # raw xy + sigmoid(v), same [B,5,3,A] packing
    new += [helper.make_node("Concat", ["kpt_xy", "kpt_vs"], ["kpt_raw4"], name="kpt_raw_concat", axis=2),
            helper.make_node("Reshape", ["kpt_raw4", "kpt_shape3"], ["kpt_rawv"], name="kpt_raw_reshape")]
    kps_src = "kpt_rawv"
new.append(helper.make_node("Identity", [kps_src], ["kps"], name="kps_out"))
g.node.extend(new); g.initializer.extend(inits)
# prune to the three outputs
prod = {o: n for n in g.node for o in n.output}
need, stack = set(), ["box", "score", "kps"]
while stack:
    n = prod.get(stack.pop())
    if n is None or id(n) in need: continue
    need.add(id(n)); stack.extend(n.input)
keep = [n for n in g.node if id(n) in need]
del g.node[:]; g.node.extend(keep)
used = {i for n in g.node for i in n.input}
ki = [i for i in g.initializer if i.name in used]; del g.initializer[:]; g.initializer.extend(ki)
del g.output[:]
g.output.extend([helper.make_tensor_value_info("box", TensorProto.FLOAT, [B, 64, A]),
                 helper.make_tensor_value_info("score", TensorProto.FLOAT, [B, 1, A]),
                 helper.make_tensor_value_info("kps", TensorProto.FLOAT, [B, 15, A])])
del g.value_info[:]
onnx.checker.check_model(m); onnx.save(m, dst)


def anchors():
    out = []
    for s in (8, 16, 32):
        gy, gx = np.mgrid[:S // s, :S // s]
        out.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, s)], 1))
    return np.concatenate(out).astype(np.float32)


def decode(box, score, kps, raw):
    """-> xyxy normalised [B,4,A], score [B,A], kps xy normalised [B,5,2,A] (production layout)."""
    an = anchors(); gx, gy, s = an[:, 0], an[:, 1], an[:, 2]
    z = box.reshape(len(box), 4, 16, A).astype(np.float64); z = np.exp(z - z.max(2, keepdims=True))
    d = (z * np.arange(16).reshape(1, 1, 16, 1)).sum(2) / z.sum(2)
    cx, cy = (gx + 0.5) * s, (gy + 0.5) * s
    xyxy = np.stack([cx - d[:, 0] * s, cy - d[:, 1] * s, cx + d[:, 2] * s, cy + d[:, 3] * s], 1) / S
    k = kps.reshape(len(kps), 5, 3, A)[:, :, :2]
    if raw:
        k = np.stack([(2 * k[:, :, 0] + gx) * s, (2 * k[:, :, 1] + gy) * s], 2) / S
    return xyxy, score[:, 0], k


if __name__ == "__main__":
    x = np.random.rand(B, S, S, 3).astype(np.float32)
    ref = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    box, score, kps = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"images": x})
    xyxy, sc, k = decode(box, score, kps, V == "raw")
    kr = ref[:, 5:].reshape(B, 5, 3, A)[:, :, :2]
    print(f"OK {dst}: box {box.shape} [{box.min():.2f},{box.max():.2f}] score {score.shape} kps {kps.shape} "
          f"[{kps.min():.2f},{kps.max():.2f}] parity box {np.abs(xyxy - ref[:, :4]).max():.1e} "
          f"score {np.abs(sc - ref[:, 4]).max():.1e} kps {np.abs(k - kr).max():.1e}")
