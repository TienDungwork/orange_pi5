#!/usr/bin/env python3
"""Calibration sets (float32 NHWC RGB in [0,1]) for the ALPR CIX graphs.
  plate: samples/calib_plate (100, the exact pi5 plate calibration images, already letterboxed 512 pad 114, BGR jpg)
  digit: samples/crops_plate (977 pi5 plate crops made with 4% padding) with the padding trimmed back
         (runtime feeds the exact unpadded box), letterboxed to 256 pad 114 like helpers.py; 480 random crops
  attr : samples/car_attr_calib_240 (100 car crops, stretched to 240)"""
import glob, random, sys, cv2, numpy as np
sys.path.insert(0, 'ref'); from alpr_ref import letterbox_rgb
random.seed(0)
P = np.stack([cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in sorted(glob.glob('samples/calib_plate/*.jpg'))])
assert P.shape[1:] == (512, 512, 3), P.shape
np.save('datasets/calib_plate_512.npy', P.astype(np.float32) / 255); print('plate', P.shape)
fs = sorted(glob.glob('samples/crops_plate/*.jpg')); fs = random.sample(fs, 480); D = []
for f in fs:
    im = cv2.imread(f); h, w = im.shape[:2]
    tx, ty = int(round(w * 0.04 / 1.08)), int(round(h * 0.04 / 1.08))
    im = im[ty:h - ty, tx:w - tx]
    D.append(letterbox_rgb(im, 256, 256)[0])
np.save('datasets/calib_digit_256.npy', np.stack(D).astype(np.float32) / 255); print('digit', len(D))
A = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), (240, 240), interpolation=cv2.INTER_LINEAR)
              for f in sorted(glob.glob('samples/car_attr_calib_240/*.jpg'))])
np.save('datasets/calib_attr_240.npy', A.astype(np.float32) / 255); print('attr', A.shape)
