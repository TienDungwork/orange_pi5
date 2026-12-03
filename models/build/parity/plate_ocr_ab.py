#!/usr/bin/env python3
"""Plate reading at model level on hand-read plates (eval/plates/gt_plates.json: 52 instances of 33 plates in
traffic_4min.mp4, 2688x1520), the two pipelines side by side:
  aioc: server_aioc geometry - vehicle box y2 + 10 px (1080-line), expanded 30 % -> kpt 320 (conf 0.3, corners
        >= 0.25, 3 suffice) -> warp -> digit_yl11s 320 (conf 0.5, NMS 0.5) -> their char assembler
  pi5:  the current box - vehicle box + 5 % -> kpt 320 (conf 0.5, all 4 corners >= 0.5 else box cut) -> digit_256
        (conf 0.4, NMS 0.45) -> the ALPR assembler (x-left LSQ, 0.6 x median height, >= 4 chars)
The kpt model is the same graph in both (export_parity.py check). Backends: ort (FP32 ONNX, rknn-toolkit2 venv) or
rknn (NPU, rknnlite, system python3).
usage: plate_ocr_ab.py BACKEND DIR KPT DIGIT320 DIGIT256      (DIR = frames + items.json from grab_gt_frames.py)"""
import json
import sys

import cv2
import numpy as np

CH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Net:
    def __init__(self, backend, path):
        self.backend = backend
        if backend == "ort":
            import onnxruntime as ort
            self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.n = self.s.get_inputs()[0].name
            self.nchw = self.s.get_inputs()[0].shape[1] == 3
        else:
            from rknnlite.api import RKNNLite
            self.r = RKNNLite()
            assert self.r.load_rknn(path) == 0 and self.r.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0

    def __call__(self, img_u8):  # HWC RGB uint8
        if self.backend == "ort":
            x = img_u8.astype(np.float32)[None] / 255.0
            if self.nchw:
                x = x.transpose(0, 3, 1, 2)
            return [np.asarray(o, np.float32) for o in self.s.run(None, {self.n: x})]
        return [np.asarray(o, np.float32) for o in self.r.inference(inputs=[img_u8[None]], data_format="nhwc")]


def letterbox(im, S, pad=114):
    h, w = im.shape[:2]
    r = min(S / w, S / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    can = np.full((S, S, 3), pad, np.uint8)
    x, y = (S - nw) // 2, (S - nh) // 2
    can[y:y + nh, x:x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return can, r, x, y


def kpt_best(outs, S):
    """9 outputs (box, conf, kpt per stride 8/16/32) -> (conf, [4,3] corners in input px, vis sigmoid)"""
    best, bk = -1, None
    for b in range(3):
        s = 8 << b
        conf = outs[3 * b + 1].reshape(-1)
        k = outs[3 * b + 2].reshape(12, -1)
        gw = S // s
        i = int(conf.argmax())
        if conf[i] > best:
            gx, gy = i % gw, i // gw
            c = np.zeros((4, 3))
            for j in range(4):
                c[j, 0] = (k[3 * j, i] * 2 + gx) * s
                c[j, 1] = (k[3 * j + 1, i] * 2 + gy) * s
                c[j, 2] = 1 / (1 + np.exp(-k[3 * j + 2, i]))
            best, bk = float(conf[i]), c
    return best, bk


def warp(img, q):
    w = int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    w, h = min(w, 1024), min(h, 384)
    if w < 10 or h < 6:
        return None
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def det_decode(box, cls, S, conf, nms, levels):
    strides = [8, 16, 32][:levels]
    anc = []
    for s in strides:
        gy, gx = np.mgrid[:S // s, :S // s]
        anc.append(np.stack([(gx.ravel() + .5) * s, (gy.ravel() + .5) * s, np.full(gx.size, s)], 1))
    anc = np.concatenate(anc)
    box, cls = box.reshape(64, -1), cls.reshape(cls.shape[-2] if cls.ndim == 3 else cls.shape[0], -1)
    sc, c = cls.max(0), cls.argmax(0)
    m = sc >= conf
    if not m.any():
        return np.zeros((0, 6))
    b = box[:, m].reshape(4, 16, -1)
    e = np.exp(b - b.max(1, keepdims=True))
    d = (e * np.arange(16).reshape(1, 16, 1)).sum(1) / e.sum(1)
    a = anc[m]
    xyxy = np.stack([a[:, 0] - d[0] * a[:, 2], a[:, 1] - d[1] * a[:, 2], a[:, 0] + d[2] * a[:, 2], a[:, 1] + d[3] * a[:, 2]], 1)
    dets = np.concatenate([xyxy, sc[m, None], c[m, None]], 1)
    dets = dets[np.argsort(-dets[:, 4])]
    keep = []
    for i in range(len(dets)):
        if all(dets[j, 5] != dets[i, 5] or iou(dets[j], dets[i]) <= nms for j in keep):
            keep.append(i)
    return dets[keep]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def assemble_aioc(d):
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
    sp = (res.min() + res.max()) / 2
    top = [i for i in range(len(k)) if not two or res[i] <= sp]
    bot = [i for i in range(len(k)) if two and res[i] > sp]
    return "".join(CH[int(k[i, 5])] for i in sorted(top, key=lambda i: cx[i]) + sorted(bot, key=lambda i: cx[i]))


def assemble_pi5(d):
    if not len(d):
        return ""
    xs, ys, hs = d[:, 0], (d[:, 1] + d[:, 3]) / 2, d[:, 3] - d[:, 1]
    n = len(d)
    if n >= 2 and xs.max() > xs.min():
        a, b = np.polyfit(xs, ys, 1)
        res = ys - (a * xs + b)
    else:
        res = ys - ys.mean()
    two = n >= 4 and res.max() - res.min() > 0.6 * np.median(hs)
    thr = (res.min() + res.max()) / 2
    top = [i for i in range(n) if not (two and res[i] >= thr)]
    bot = [i for i in range(n) if two and res[i] >= thr]
    key = lambda i: (xs[i], d[i, 5])  # noqa: E731
    return "".join(CH[int(d[i, 5])] for i in sorted(top, key=key) + sorted(bot, key=key))


def read(img, vb, mode, kpt, dig, H):
    x1, y1, x2, y2 = vb
    if mode == "aioc":
        y2 = min(img.shape[0], y2 + 10 * H / 1080)
        ew, eh = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        r = [x1 - ew, y1 - eh, x2 + ew, y2 + eh]
    else:
        w, h = x2 - x1, y2 - y1
        r = [x1 - .05 * w, y1 - .05 * h, x2 + .05 * w, y2 + .05 * h]
    r = [int(max(0, r[0])), int(max(0, r[1])), int(min(img.shape[1], r[2])), int(min(img.shape[0], r[3]))]
    crop = img[r[1]:r[3], r[0]:r[2]]
    lb, s, px, py = letterbox(crop, 320)
    conf, k = kpt_best(kpt(lb), 320)
    if k is None or conf < (0.3 if mode == "aioc" else 0.5):
        return "", "no plate"
    k[:, 0] = (k[:, 0] - px) / s
    k[:, 1] = (k[:, 1] - py) / s
    vis_thr = 0.25 if mode == "aioc" else 0.5
    good = k[:, 2] >= vis_thr
    q = k[:, :2].copy()
    plate = None
    if mode == "aioc" and good.sum() == 3:
        m = int(np.where(~good)[0][0])
        q[m] = q[(m + 3) % 4] + q[(m + 1) % 4] - q[(m + 2) % 4]
    if good.sum() >= (3 if mode == "aioc" else 4):
        plate = warp(crop, q)
    if plate is None:  # cut the corners' box
        bx1, by1 = max(0, int(q[:, 0].min())), max(0, int(q[:, 1].min()))
        bx2, by2 = min(crop.shape[1], int(q[:, 0].max())), min(crop.shape[0], int(q[:, 1].max()))
        if bx2 - bx1 < 16 or by2 - by1 < 8:
            return "", "tiny"
        plate = crop[by1:by2, bx1:bx2]
    S = 320 if mode == "aioc" else 256
    pl, _, _, _ = letterbox(plate, S)
    o = dig(pl)
    if len(o) > 2:  # the pi5 ALPR split-head ONNX: per level box 64 + cls (+ cls sum) -> concatenated
        npb = 3 if len(o) == 6 else 2
        o = [np.concatenate([o[k * npb].reshape(64, -1) for k in range(len(o) // npb)], 1),
             np.concatenate([o[k * npb + 1].reshape(o[1].shape[1], -1) for k in range(len(o) // npb)], 1)]
    o = sorted(o, key=lambda a: -a.size)  # box (64 x A) is the larger output
    levels = 3 if mode == "aioc" else 2
    d = det_decode(o[0], o[1], S, 0.5 if mode == "aioc" else 0.4, 0.5 if mode == "aioc" else 0.45, levels)
    return (assemble_aioc(d) if mode == "aioc" else assemble_pi5(d)), "ok"


def main():
    backend, d, kptp, d320, d256 = sys.argv[1:6]
    items = json.load(open(d + "/items.json"))
    kpt, dig320, dig256 = Net(backend, kptp), Net(backend, d320), Net(backend, d256)
    res = {"aioc": [], "pi5": []}
    for it in items:
        img = cv2.cvtColor(cv2.imread(d + "/" + it["file"]), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        vb = [it["veh_box"][0] * W, it["veh_box"][1] * H, it["veh_box"][2] * W, it["veh_box"][3] * H]
        for mode, dig in (("aioc", dig320), ("pi5", dig256)):
            t, why = read(img, vb, mode, kpt, dig, H)
            res[mode].append((it["text"], t, why))
    for mode, r in res.items():
        ok = sum(g == t for g, t, _ in r)
        ced = sum(sum(a != b for a, b in zip(g, t)) + abs(len(g) - len(t)) for g, t, _ in r)
        nchar = sum(len(g) for g, _, _ in r)
        print(f"{backend} {mode}: exact {ok}/{len(r)} = {ok / len(r):.3f}; char errors {ced}/{nchar} "
              f"(acc {1 - ced / nchar:.3f}); no plate {sum(w != 'ok' for _, _, w in r)}")
    for (g, a, _), (_, p, _) in zip(res["aioc"], res["pi5"]):
        if a != g or p != g:
            print(f"  GT {g:10s} aioc {a:10s} pi5 {p:10s}")


if __name__ == "__main__":
    main()
