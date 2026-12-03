#!/usr/bin/env python3
"""Frames from a video for calibration / evaluation: one every --every seconds in [--start, --end), black or flat
frames skipped (RTSP recordings have black parts), written as JPEG q95 <out>/<prefix>_<ms>.jpg.
  python grab_frames.py video.mp4 frames/xe1 --every 0.5 --end 59.6"""
import argparse, os
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--every", type=float, default=0.5)
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=1e9)
ap.add_argument("--prefix", default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
pre = a.prefix or os.path.splitext(os.path.basename(a.video))[0]
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
if not 1 <= fps <= 120:
    fps = 25.0  # raw .h265/.h264 elementary streams report no rate
step = max(1, round(a.every * fps))
kept = skipped = k = 0
shape = None
while k < a.end * fps:  # sequential read: raw elementary streams cannot seek
    ok, f = cap.read()
    if not ok:
        break
    k += 1
    if k - 1 < a.start * fps or (k - 1) % step:
        continue
    shape = f.shape
    if f.max() < 30 or f.std() < 8:
        skipped += 1
        continue
    cv2.imwrite(os.path.join(a.out, f"{pre}_{int((k - 1) / fps * 1000):06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    kept += 1
print(f"{a.video}: {shape[1] if shape else 0}x{shape[0] if shape else 0} @ {fps:.1f} fps, {k} frames read -> "
      f"{kept} kept, {skipped} black/flat skipped")
