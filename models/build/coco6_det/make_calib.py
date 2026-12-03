#!/usr/bin/env python3
"""Calibration set letterboxed exactly like the Pi pipeline
(GStreamer videoscale add-borders=true -> centred black borders).
Mixes several sources (SOURCE_GLOB:COUNT), skips black frames (RTSP test video has black parts).
Output: float32 NHWC RGB in [0,1], shape [N,H,W,3]."""
import argparse, glob, random
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--source", action="append", required=True, help="GLOB:COUNT, repeatable")
ap.add_argument("--height", type=int, default=384)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--output", required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed)

picked = []
for spec in a.source:
    pattern, count = spec.rsplit(":", 1)
    files = sorted(glob.glob(pattern))
    good = []
    for f in random.sample(files, len(files)):
        img = cv2.imread(f)
        if img is None or img.max() < 30 or img.std() < 8:
            continue
        good.append(img)
        if len(good) == int(count):
            break
    print(f"{pattern}: {len(good)} images (of {len(files)})")
    picked += good

random.shuffle(picked)
out = np.zeros((len(picked), a.height, a.width, 3), np.float32)
for k, img in enumerate(picked):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(a.width / w, a.height / h)
    nw, nh = round(w * s), round(h * s)
    x0, y0 = (a.width - nw) // 2, (a.height - nh) // 2
    out[k, y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
mx = out.reshape(len(out), -1).max(1)
print(f"{a.output}: {out.shape}, per-image max median {np.median(mx):.3f}, min {mx.min():.3f}")
np.save(a.output, out)
