#!/usr/bin/env python3
"""Calibration v2 (adds motorbikes; the pi5 plate set is 100 car crops only, and INT8 then misses every white
two-line motorbike plate). Extra source: samples/vcrops = vehicle crops (no padding) cut by FP32 veh_320 from
video/traffic_4min.mp4 (every 2 s) and samples/captures (veh_crops.py); none of them is in samples/val_plate.
  plate: 100 calib_plate + 200 vcrops (150 motorbike, 50 car), letterboxed 512 pad 114          -> 300
  digit: 380 trimmed crops_plate (see make_calib_alpr.py) + 100 unpadded plate crops cut by the FP32 plate model
         from vcrops (exactly as PlateRecognize), letterboxed 256 pad 114                          -> 480
  attr : 100 car_attr_calib_240 + all car vcrops, stretched 240                                    -> 151"""
import glob, os, random, sys, cv2, numpy as np
sys.path.insert(0, 'ref'); from alpr_ref import letterbox_rgb, Yolo, ONNX
random.seed(0)
vc = sorted(glob.glob('samples/vcrops/*.jpg')); moto = [f for f in vc if f.endswith('_c1.jpg')]; car = [f for f in vc if f.endswith('_c0.jpg')]
pv = random.sample(moto, 150) + random.sample(car, 50)
P = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in sorted(glob.glob('samples/calib_plate/*.jpg'))]
P += [letterbox_rgb(cv2.imread(f), 512, 512)[0] for f in pv]
random.shuffle(P); np.save('datasets/calib2_plate_512.npy', np.stack(P).astype(np.float32) / 255); print('plate', len(P))
pl = Yolo(os.path.join(ONNX, 'plate_512_rknn.onnx'), 0.25, 0.45); extra = []
for f in random.sample(vc, len(vc)):
    im = cv2.imread(f); H, W = im.shape[:2]; d = pl.infer(im)
    if not d: continue
    b = d[0]; x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(W, int(b[2])), min(H, int(b[3]))
    if x2 - x1 < 16 or y2 - y1 < 8: continue
    extra.append(letterbox_rgb(im[y1:y2, x1:x2], 256, 256)[0])
    if len(extra) == 100: break
fs = random.sample(sorted(glob.glob('samples/crops_plate/*.jpg')), 380); Dg = []
for f in fs:
    im = cv2.imread(f); h, w = im.shape[:2]; tx, ty = int(round(w * 0.04 / 1.08)), int(round(h * 0.04 / 1.08))
    Dg.append(letterbox_rgb(im[ty:h - ty, tx:w - tx], 256, 256)[0])
Dg += extra; random.shuffle(Dg); np.save('datasets/calib2_digit_256.npy', np.stack(Dg).astype(np.float32) / 255); print('digit', len(Dg), 'extra', len(extra))
A = [cv2.resize(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), (240, 240), interpolation=cv2.INTER_LINEAR)
     for f in sorted(glob.glob('samples/car_attr_calib_240/*.jpg')) + car]
np.save('datasets/calib2_attr_240.npy', np.stack(A).astype(np.float32) / 255); print('attr', len(A))
