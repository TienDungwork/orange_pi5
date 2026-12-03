#!/usr/bin/env python3
"""Conversion fidelity of the crop models (FP32 ONNX vs RKNN on the NPU), with the engine's pre-processing
(det: letterbox pad 114; cls: stretched), on crops gen_crops.py cut from frames NOT used for calibration.
  ref:  fid_crops.py ref KIND MODEL.onnx "crop glob" OUT.npz        (onnxruntime FP32; rknn-toolkit2 venv)
  run:  fid_crops.py run KIND MODEL.rknn OUT.npz [classes]          (rknnlite NPU; system python3)
KIND: det (box [1,64|4,A] + cls [1,nc,A], strides 8/16/32), cls (one or more logits outputs).
det: per crop, boxes conf >= CONF after per-class NMS; matched to the FP32 boxes (same class, IoU >= 0.5) ->
recall / precision; digits (nc 36): also the assembled text (server_aioc char_assembler) equality.
cls: per output head, argmax agreement and mean prob of the FP32 winner."""
import glob
import sys

import cv2
import numpy as np

CONF = {36: 0.5, 3: 0.5}
NMS = {36: 0.5, 3: 0.7}
CH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def letterbox(im, S):
    h, w = im.shape[:2]
    r = min(S / w, S / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    can = np.full((S, S, 3), 114, np.uint8)
    x, y = (S - nw) // 2, (S - nh) // 2
    can[y:y + nh, x:x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return can


def load(path, kind, S):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return letterbox(im, S) if kind == "det" else cv2.resize(im, (S, S), interpolation=cv2.INTER_LINEAR)


def decode(box, cls, S, nc):
    reg = box.shape[0]
    strides = [8, 16, 32]
    anc = []
    for s in strides:
        gy, gx = np.mgrid[:S // s, :S // s]
        anc.append(np.stack([(gx.ravel() + .5) * s, (gy.ravel() + .5) * s, np.full(gx.size, s)], 1))
    anc = np.concatenate(anc)
    sc, c = cls.max(0), cls.argmax(0)
    m = sc >= CONF[nc]
    if not m.any():
        return np.zeros((0, 6))
    if reg == 64:
        b = box[:, m].reshape(4, 16, -1)
        e = np.exp(b - b.max(1, keepdims=True))
        d = (e * np.arange(16).reshape(1, 16, 1)).sum(1) / e.sum(1)
    else:
        d = box[:, m]
    a = anc[m]
    xyxy = np.stack([a[:, 0] - d[0] * a[:, 2], a[:, 1] - d[1] * a[:, 2], a[:, 0] + d[2] * a[:, 2], a[:, 1] + d[3] * a[:, 2]], 1)
    dets = np.concatenate([xyxy, sc[m, None], c[m, None]], 1)
    dets = dets[np.argsort(-dets[:, 4])]
    keep = []
    for i in range(len(dets)):
        ok = True
        for j in keep:
            if dets[j, 5] == dets[i, 5] and iou(dets[j], dets[i]) > NMS[nc]:
                ok = False
                break
        if ok:
            keep.append(i)
    return dets[keep]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def assemble(d):
    d = d[np.argsort(-d[:, 4], kind="stable")]
    kept = []
    for b in d:
        if all(iou(b, k) <= 0.40 for k in kept):
            kept.append(b)
    if not kept:
        return ""
    k = np.array(kept)
    cx, cy = (k[:, 0] + k[:, 2]) / 2, (k[:, 1] + k[:, 3]) / 2
    if len(k) == 1:
        return CH[int(k[0, 5])]
    avg_h = (k[:, 3] - k[:, 1]).mean()
    mx, my = cx.mean(), cy.mean()
    var = ((cx - mx) ** 2).sum()
    sl = ((cx - mx) * (cy - my)).sum() / var if var > 1e-6 else 0.0
    res = cy - (sl * cx + (my - sl * mx))
    two = avg_h > 0 and (res.max() - res.min()) / avg_h > 0.5
    split = (res.min() + res.max()) / 2
    top = [i for i in range(len(k)) if not two or res[i] <= split]
    bot = [i for i in range(len(k)) if two and res[i] > split]
    order = sorted(top, key=lambda i: cx[i]) + sorted(bot, key=lambda i: cx[i])
    return "".join(CH[int(k[i, 5])] for i in order)


def main():
    mode, kind = sys.argv[1], sys.argv[2]
    if mode == "ref":
        import onnxruntime as ort
        model, pat, out = sys.argv[3], sys.argv[4], sys.argv[5]
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        S = sess.get_inputs()[0].shape[1]
        files = sorted(glob.glob(pat))
        outs = {"files": np.array(files)}
        res = [[] for _ in sess.get_outputs()]
        for f in files:
            x = load(f, kind, S).astype(np.float32)[None] / 255.0
            for k, o in enumerate(sess.run(None, {sess.get_inputs()[0].name: x})):
                res[k].append(o[0])
        for k, r in enumerate(res):
            outs[f"o{k}"] = np.stack(r).astype(np.float32)
        outs["S"] = np.array(S)
        np.savez_compressed(out, **outs)
        print("ref", out, len(files), [outs[f"o{k}"].shape for k in range(len(res))])
        return
    from rknnlite.api import RKNNLite
    model, refp = sys.argv[3], sys.argv[4]
    z = np.load(refp)
    ref = {k: z[k] for k in z.files}  # NpzFile re-reads (and decompresses) an array on every access: load once
    S = int(ref["S"])
    files = list(ref["files"])
    nout = len([k for k in ref if k.startswith("o")])
    rk = RKNNLite()
    assert rk.load_rknn(model) == 0 and rk.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
    if kind == "cls":
        agree = np.zeros(nout)
        pwin = np.zeros(nout)
        for i, f in enumerate(files):
            o = rk.inference(inputs=[load(f, kind, S)[None]], data_format="nhwc")
            for k in range(nout):
                r = ref[f"o{k}"][i].ravel()
                q = np.asarray(o[k], np.float32).ravel()
                agree[k] += r.argmax() == q.argmax()
                e = np.exp(q - q.max())
                pwin[k] += (e / e.sum())[r.argmax()]
        n = len(files)
        print(f"{model}: {n} crops; argmax agreement per head {np.round(agree / n, 4).tolist()}; "
              f"mean NPU prob of the FP32 winner {np.round(pwin / n, 3).tolist()}")
        return
    tp = fp = fn = 0
    texts = same = 0
    for i, f in enumerate(files):
        o = rk.inference(inputs=[load(f, kind, S)[None]], data_format="nhwc")
        rb, rc = ref["o0"][i], ref["o1"][i]
        nc = rc.shape[0]
        qb = np.asarray(o[0], np.float32).reshape(rb.shape)
        qc = np.asarray(o[1], np.float32).reshape(rc.shape)
        R, Q = decode(rb, rc, S, nc), decode(qb, qc, S, nc)
        used = set()
        for r in R:
            best, bj = 0, -1
            for j, q in enumerate(Q):
                if j in used or q[5] != r[5]:
                    continue
                v = iou(r, q)
                if v > best:
                    best, bj = v, j
            if best >= 0.5:
                tp += 1
                used.add(bj)
            else:
                fn += 1
        fp += len(Q) - len(used)
        if nc == 36:
            tr, tq = assemble(R), assemble(Q)
            if tr:
                texts += 1
                same += tr == tq
    msg = f"{model}: {len(files)} crops; boxes vs FP32 recall {tp / max(1, tp + fn):.4f} precision {tp / max(1, tp + fp):.4f} (FP32 {tp + fn})"
    if texts:
        msg += f"; plate text identical {same}/{texts} = {same / texts:.4f}"
    print(msg)


if __name__ == "__main__":
    main()
