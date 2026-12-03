#!/usr/bin/env python3
"""Quantised graph (cixbuild optimizer output, simulated with the optimizer's own forward) vs the FP32 ONNX on
held-out frames, decoded like the engine (DFL on the CPU, class-aware NMS 0.45, conf --conf).
Run inside the builder image after a build (needs out_<cfg>/internal/<cfg>_quant.{txt,bin}):
  python3 compare_quant.py model/vehdfl_640x384_b8.onnx run_<cfg>/out_<cfg>/internal/<cfg>_quant --frames 'eval/*/*.jpg'
Reports: boxes per frame (FP32 / INT8), FP32 boxes matched by an INT8 box at IoU >= 0.5 (class-agnostic), mean IoU of
the matches, class agreement, |score| difference, and the raw-tensor correlation."""
import argparse, glob
import cv2
import numpy as np
import onnxruntime as ort

from compare_fp32 import decode, letterbox, match, to_src

ap = argparse.ArgumentParser()
ap.add_argument("onnx"); ap.add_argument("quant", help="IR prefix: <prefix>.txt / <prefix>.bin")
ap.add_argument("--frames", default="eval/*/*.jpg")
ap.add_argument("--conf", type=float, default=0.35)
a = ap.parse_args()

from AIPUBuilder.Optimizer.tools.optimizer_forward import OptForward  # noqa: E402

sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
B, H, W = sess.get_inputs()[0].shape[:3]
A = sess.get_outputs()[0].shape[2]
strides = (8, 16) if A == (H // 8) * (W // 8) + (H // 16) * (W // 16) else (8, 16, 32)
q = OptForward(a.quant + ".txt", a.quant + ".bin")
files = sorted(glob.glob(a.frames))
files = files[:len(files) // B * B]
n_ref = n_q = n_m = agree = 0
ious, serr, corr_b, corr_c = [], [], [], []
for k in range(0, len(files), B):
    imgs = [cv2.imread(f) for f in files[k:k + B]]
    lbs = [letterbox(im, W, H) for im in imgs]
    x = np.stack([l[0] for l in lbs])
    rb, rc = sess.run(None, {"images": x})
    outs = q.forward([x], transfer_to_float=True)
    qb, qc = (outs[0], outs[1]) if outs[0].shape[1] == 64 else (outs[1], outs[0])
    qb = np.asarray(qb, np.float32).reshape(rb.shape); qc = np.asarray(qc, np.float32).reshape(rc.shape)
    corr_b.append(np.corrcoef(qb.ravel(), rb.ravel())[0, 1]); corr_c.append(np.corrcoef(qc.ravel(), rc.ravel())[0, 1])
    for i, (_, s, px, py) in enumerate(lbs):
        r = to_src(decode(rb[i], rc[i], W, H, strides, a.conf), s, px, py)
        p = to_src(decode(qb[i], qc[i], W, H, strides, a.conf), s, px, py)
        m = match(r, p)
        n_ref += len(r); n_q += len(p); n_m += len(m)
        for ir, jp, v in m:
            ious.append(v); agree += int(r[ir, 5] == p[jp, 5]); serr.append(abs(r[ir, 4] - p[jp, 4]))
nf = len(files)
print(f"{a.quant.split('/')[-1]} vs FP32, {nf} frames, conf {a.conf}: boxes/frame FP32 {n_ref / nf:.2f} INT8 {n_q / nf:.2f} | "
      f"FP32 boxes matched {n_m}/{n_ref} = {n_m / max(n_ref, 1):.3f}, INT8 boxes matched {n_m / max(n_q, 1):.3f} | "
      f"mean IoU {np.mean(ious):.4f} (p10 {np.percentile(ious, 10):.3f}) | class agree {agree / max(n_m, 1):.4f} | "
      f"|score d| mean {np.mean(serr):.4f} max {np.max(serr):.3f} | tensor corr box {np.mean(corr_b):.4f} cls {np.mean(corr_c):.4f}")
