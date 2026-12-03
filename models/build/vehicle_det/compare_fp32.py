#!/usr/bin/env python3
"""FP32 check of the vehicle model against coco6_det (both cut before the DFL, decoded like the engine) on frames.
Used to pick the NPU input size: the model was trained at 320 (square), coco6 runs at 640x384.
  python compare_fp32.py <coco6dfl_640x384_b2.onnx> <vehdfl_WxH_b1.onnx>... --frames 'eval/*/*.jpg'
Per frame: vehicles found by each model at --conf; match class-agnostic at IoU >= 0.5 (--match cover: or the coco6 box >= 80 % inside a vehicle box <= 4x its area,
since the vehicle model's motorbike box includes the rider) (coco6 car/bus/truck -> car,
motorbike/bicycle -> motorbike). Recall vs coco6 = matched / coco6 vehicles (by box height: <48 px, 48-96, >=96 in
source pixels); 'extra' = vehicle-model boxes coco6 does not have; class agreement on the matched pairs."""
import argparse, glob, re
import cv2
import numpy as np
import onnxruntime as ort

COCO6 = ["person", "bicycle", "car", "motorbike", "bus", "truck"]
COCO_TO_VEH = {1: 1, 2: 0, 3: 1, 4: 0, 5: 0}  # -> 0 car, 1 motorbike (person dropped)


def letterbox(img, w, h):
    """centred black letterbox (the engine's frame stage), RGB float [0,1] NHWC; returns (x, scale, px, py)."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    s = min(w / img.shape[1], h / img.shape[0])
    nw, nh = round(img.shape[1] * s), round(img.shape[0] * s)
    px, py = (w - nw) // 2, (h - nh) // 2
    out = np.zeros((h, w, 3), np.float32)
    out[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
    return out, s, px, py


def decode(box, cls, w, h, strides, conf, nms=0.45):
    """one frame: box [64,A] logits, cls [N,A] scores -> [(x1,y1,x2,y2,score,c)] in input pixels."""
    best = cls.argmax(0); sc = cls.max(0); idx = np.where(sc >= conf)[0]
    if not len(idx):
        return []
    anc = np.concatenate([np.stack([(np.mgrid[:h // s, :w // s][1].ravel() + .5) * s,
                                    (np.mgrid[:h // s, :w // s][0].ravel() + .5) * s,
                                    np.full((h // s) * (w // s), s)], 1) for s in strides])[idx]
    z = box[:, idx].reshape(4, 16, -1).astype(np.float64)
    z = np.exp(z - z.max(1, keepdims=True)); d = (z * np.arange(16).reshape(1, 16, 1)).sum(1) / z.sum(1)
    xyxy = np.stack([anc[:, 0] - d[0] * anc[:, 2], anc[:, 1] - d[1] * anc[:, 2],
                     anc[:, 0] + d[2] * anc[:, 2], anc[:, 1] + d[3] * anc[:, 2]], 1)
    out = []
    for c in np.unique(best[idx]):
        m = best[idx] == c; b = xyxy[m]; s = sc[idx][m]; o = np.argsort(-s); b, s = b[o], s[o]
        dead = np.zeros(len(b), bool)
        for i in range(len(b)):
            if dead[i]:
                continue
            out.append((*b[i], s[i], int(c))); dead |= iou(b[i:i + 1], b)[0] > nms
    return out


def iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2]); br = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(br - tl, 0, None).prod(2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def to_src(dets, s, px, py):
    return np.asarray([[(d[0] - px) / s, (d[1] - py) / s, (d[2] - px) / s, (d[3] - py) / s, d[4], d[5]] for d in dets]
                      ).reshape(-1, 6)


def cover(r, p):
    """IoU, or for a reference box mostly inside a prediction at most 4x its area (the vehicle model's motorbike box
    includes the rider, coco6's motorcycle box does not): the covered fraction of the reference box."""
    tl = np.maximum(r[:, None, :2], p[None, :, :2]); br = np.minimum(r[:, None, 2:4], p[None, :, 2:4])
    inter = np.clip(br - tl, 0, None).prod(2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    a_r, a_p = ar(r)[:, None], ar(p)[None]
    cov = np.where(a_p <= 4 * a_r, inter / (a_r + 1e-9), 0)
    return np.maximum(inter / (a_r + a_p - inter + 1e-9), np.where(cov >= 0.8, 0.5 + 0 * cov, 0))


MATCH = "iou"


def match(r, p, thr=0.5):
    """greedy match (IoU, or IoU-or-covered with --match cover) -> list of (i_ref, j_pred, score)"""
    if not len(r) or not len(p):
        return []
    M = iou(r[:, :4], p[:, :4]) if MATCH == "iou" else cover(r[:, :4], p[:, :4]); pairs, ur, up = [], set(), set()
    for k in np.argsort(-M, axis=None):
        i, j = divmod(int(k), M.shape[1])
        if M[i, j] < thr:
            break
        if i in ur or j in up:
            continue
        ur.add(i); up.add(j); pairs.append((i, j, M[i, j]))
    return pairs


class Det:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        shp = self.sess.get_inputs()[0].shape  # [B,H,W,3]
        self.b, self.h, self.w = shp[0], shp[1], shp[2]
        a = self.sess.get_outputs()[0].shape[2]
        self.strides = (8, 16) if a == (self.h // 8) * (self.w // 8) + (self.h // 16) * (self.w // 16) else (8, 16, 32)
        self.name = path

    def run(self, img, conf):
        x, s, px, py = letterbox(img, self.w, self.h)
        box, cls = self.sess.run(None, {"images": np.repeat(x[None], self.b, 0)})
        return to_src(decode(box[0], cls[0], self.w, self.h, self.strides, conf), s, px, py)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("coco6"); ap.add_argument("veh", nargs="+")
    ap.add_argument("--frames", default="eval/*/*.jpg")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--match", choices=["iou", "cover"], default="iou")
    a = ap.parse_args()
    MATCH = a.match
    files = sorted(glob.glob(a.frames))
    ref = Det(a.coco6)
    vehs = [Det(p) for p in a.veh]
    groups = sorted({re.sub(r".*/([^/]+)/[^/]+$", r"\1", f) for f in files}) + ["all"]
    stats = {v.name: {g: np.zeros(10) for g in groups} for v in vehs}
    for f in files:
        img = cv2.imread(f); g = re.sub(r".*/([^/]+)/[^/]+$", r"\1", f)
        r = ref.run(img, a.conf); r = r[np.isin(r[:, 5], list(COCO_TO_VEH))]
        r[:, 5] = [COCO_TO_VEH[int(c)] for c in r[:, 5]]
        hgt = r[:, 3] - r[:, 1]; bins = [(hgt < 48), (hgt >= 48) & (hgt < 96), hgt >= 96]
        for v in vehs:
            p = v.run(img, a.conf); m = match(r, p)
            hit = np.zeros(len(r), bool); agree = 0
            for i, j, _ in m:
                hit[i] = True; agree += int(r[i, 5] == p[j, 5])
            row = np.asarray([len(r), len(p), len(m), agree, len(p) - len(m),
                              bins[0].sum(), (hit & bins[0]).sum(), bins[1].sum(), (hit & bins[1]).sum(), (hit & bins[2]).sum()])
            stats[v.name][g] += row; stats[v.name]["all"] += row
    for v in vehs:
        print(f"== {v.name} ({v.w}x{v.h}, strides {v.strides}) vs coco6 640x384, conf {a.conf}, {len(files)} frames")
        for g in groups:
            nr, npd, nm, ag, ex, s0, h0, s1, h1, h2 = stats[v.name][g]
            n3 = nr - s0 - s1
            print(f"  {g:8s} coco6 {nr:4.0f} veh {npd:4.0f} matched {nm:4.0f} recall {nm / max(nr, 1):.3f} "
                  f"(<48px {h0:.0f}/{s0:.0f}, 48-96 {h1:.0f}/{s1:.0f}, >=96 {h2:.0f}/{n3:.0f}) extra {ex:.0f} "
                  f"class agree {ag / max(nm, 1):.3f}")
