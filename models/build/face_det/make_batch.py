#!/usr/bin/env python3
"""Re-target the batch of the cleaned yolov8n-face p2 ONNX (b8 -> bN): input/output dims and every Reshape shape
tensor whose leading dim is the old batch. Parity: bN output == b8 output on the same frames.
usage: make_batch.py src_b8.onnx dst.onnx N"""
import sys, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
src, dst, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src); g = m.graph; B0 = g.input[0].type.tensor_type.shape.dim[0].dim_value
g.input[0].type.tensor_type.shape.dim[0].dim_value = N
g.output[0].type.tensor_type.shape.dim[0].dim_value = N
shape_inputs = {n.input[1] for n in g.node if n.op_type == "Reshape"}
cnt = 0
for i in g.initializer:
    if i.name in shape_inputs:
        a = numpy_helper.to_array(i)
        if a.ndim == 1 and a.size and a[0] == B0: a = a.copy(); a[0] = N; i.CopyFrom(numpy_helper.from_array(a, i.name)); cnt += 1
for n in g.node:
    if n.op_type == "Constant" and n.output[0] in shape_inputs:
        t = next(x for x in n.attribute if x.name == "value"); a = numpy_helper.to_array(t.t)
        if a.ndim == 1 and a.size and a[0] == B0: a = a.copy(); a[0] = N; t.t.CopyFrom(numpy_helper.from_array(a)); cnt += 1
del g.value_info[:]
onnx.checker.check_model(m); onnx.save(m, dst)
x = np.random.rand(B0, 320, 320, 3).astype(np.float32)
r = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
o = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"images": x[:N]})[0]
print(f"OK {dst}: patched {cnt} shape tensors, out {o.shape}, parity max|d| {np.abs(o - r[:N]).max():.1e}")
