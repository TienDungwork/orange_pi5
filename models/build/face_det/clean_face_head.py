#!/usr/bin/env python3
"""Rewrite the yolov8n-face p1 ONNX head into an NPU-friendly form (same output contract `face_output` [B,20,A]:
x1,y1,x2,y2 normalized, score, 5x(kx,ky normalized, kvis)).
The original export used Ultralytics' non-export Pose path (in-place `y[:, 2::3] = sigmoid(...)` -> 3 ScatterND +
Shape/Expand/Where chains, then a final Mul by `norm`). On the CIX NPU that path quantized the score channel to a
constant 0 and kvis to {0, 1.23}. Here: keypoints = Reshape [B,5,3,A] -> Split xy|v -> xy*K1+K2 (decode + normalize
folded into constants) | Sigmoid(v) -> Concat -> Reshape [B,15,A]; boxes use stride/[W,H,W,H]; no ScatterND, no final Mul.
usage: clean_face_head.py src.onnx dst.onnx"""
import sys
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src); g = m.graph
B, H, W, _ = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
P = "/m/model.22/"
strides, ax, ay = [], [], []
for s in (8, 16, 32):
    gh, gw = H // s, W // s
    yy, xx = np.mgrid[:gh, :gw]
    ax.append(xx.ravel() + 0.5); ay.append(yy.ravel() + 0.5); strides.append(np.full(gh * gw, s, np.float32))
ax, ay, st = np.concatenate(ax), np.concatenate(ay), np.concatenate(strides)
A = st.size
wh = np.asarray([W, H], np.float32).reshape(1, 1, 2, 1)
K1 = (2.0 * st.reshape(1, 1, 1, A) / wh).astype(np.float32)                       # [1,1,2,A]
K2 = ((np.stack([ax, ay]).reshape(1, 1, 2, A) - 0.5) * st.reshape(1, 1, 1, A) / wh).astype(np.float32)
boxk = (st.reshape(1, 1, A) / np.asarray([W, H, W, H], np.float32).reshape(1, 4, 1)).astype(np.float32)

out_name = g.output[0].name
# Drop the final Mul(norm) and everything that only fed the ScatterND chain: rebuild the tail.
mul2 = next(n for n in g.node if n.name == P + "Mul_2")
mul2.input[1] = "box_stride_norm"
kraw = P + "Concat_output_0"            # [B,15,A] raw keypoint conv outputs
score = P + "Sigmoid_output_0"          # [B,1,A]
new = [
    helper.make_node("Reshape", [kraw, "kpt_shape4"], ["kpt4"], name="kpt_reshape4"),
    helper.make_node("Split", ["kpt4"], ["kpt_xy", "kpt_v"], name="kpt_split", axis=2, split=[2, 1]),
    helper.make_node("Mul", ["kpt_xy", "kpt_k1"], ["kpt_xy_s"], name="kpt_mul"),
    helper.make_node("Add", ["kpt_xy_s", "kpt_k2"], ["kpt_xy_n"], name="kpt_add"),
    helper.make_node("Sigmoid", ["kpt_v"], ["kpt_vs"], name="kpt_sigmoid"),
    helper.make_node("Concat", ["kpt_xy_n", "kpt_vs"], ["kpt_dec4"], name="kpt_concat", axis=2),
    helper.make_node("Reshape", ["kpt_dec4", "kpt_shape3"], ["kpt_dec"], name="kpt_reshape3"),
    helper.make_node("Concat", [mul2.output[0], score, "kpt_dec"], [out_name], name="face_out_concat", axis=1),
]
g.initializer.extend([
    numpy_helper.from_array(np.asarray([B, 5, 3, A], np.int64), "kpt_shape4"),
    numpy_helper.from_array(np.asarray([B, 15, A], np.int64), "kpt_shape3"),
    numpy_helper.from_array(K1, "kpt_k1"), numpy_helper.from_array(K2, "kpt_k2"),
    numpy_helper.from_array(boxk, "box_stride_norm"),
])
# remove old tail: nodes producing out_name and Concat_12, then prune unused nodes backwards
nodes = [n for n in g.node if out_name not in n.output and n.name != P + "Concat_12"] + new
needed = {out_name}; keep = []
for n in reversed(nodes):
    if any(o in needed for o in n.output):
        keep.append(n); needed.update(n.input)
del g.node[:]; g.node.extend(reversed(keep))
inits = [i for i in g.initializer if i.name in needed]
del g.initializer[:]; g.initializer.extend(inits)
del g.value_info[:]
onnx.checker.check_model(m)
onnx.save(m, dst)
ops = {}
for n in g.node: ops[n.op_type] = ops.get(n.op_type, 0) + 1
print("ops:", {k: v for k, v in ops.items() if k in ("ScatterND", "Where", "Expand", "Shape", "Split", "Sigmoid")})
x = (np.random.rand(B, H, W, 3)).astype(np.float32)
import glob, cv2
fs = sorted(glob.glob("../build-yolo11s-zone/calib_mix/hcm_*.jpg"))[:B]
for k, f in enumerate(fs):
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); x[k] = cv2.resize(im, (W, H)) / 255.0
r = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
o = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
print(dst, o.shape, "parity max|d|", float(np.abs(r - o).max()), "score max", float(o[:, 4].max()))
assert np.abs(r - o).max() < 1e-4
