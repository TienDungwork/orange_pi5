#!/usr/bin/env python3
"""Calibration set for the fire/smoke graphs (as built for v0.7.7).
Frames: one every 3 s of the test videos (ffmpeg -vf "fps=1/3,scale=960:-2" -q:v 3 frames/<video>_%04d.jpg).
Every frame where the FP32 model sees fire/smoke (conf >= 0.3) + random other frames up to N, letterboxed to 640x384
(centred, black borders) exactly like the engine. Output float32 NHWC RGB in [0,1] (what cixbuild expects).
  python make_calib_fs.py model/best_fs_yolo11s_08122025.pt "frames/*.jpg" datasets/calib_fs_rgb_640x384.npy [N=160]"""
import glob, random, sys
import cv2
import numpy as np
from ultralytics import YOLO

weights, pattern, out = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 160
random.seed(0)
m = YOLO(weights)
pos, neg = [], []
for f in sorted(glob.glob(pattern)):
    r = m.predict(f, imgsz=640, conf=0.3, verbose=False)[0]
    (pos if len(r.boxes) else neg).append(f)
pick = pos + random.sample(neg, max(0, min(len(neg), N - len(pos))))
random.shuffle(pick)
H, W = 384, 640
X = np.zeros((len(pick), H, W, 3), np.float32)
for k, f in enumerate(pick):
    img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = round(w * s), round(h * s)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    X[k, y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
np.save(out, X)
print(f"{out}: {X.shape} (fire/smoke frames {len(pos)}, other {len(pick) - len(pos)})")
