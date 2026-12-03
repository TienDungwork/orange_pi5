"""Calibration stacks (uint8 [N,H,W,3] RGB, centred letterbox like the engine) for convert.py --calib-kind u8.
mkcalib.py OUT.npy W H PAD "glob:count" ["glob:count" ...]   (PAD 0 = black letterbox, 114 = grey; -1 = stretch)"""
import glob, sys
import cv2
import numpy as np

out, W, H, pad = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
imgs = []
for spec in sys.argv[5:]:
    pat, n = spec.rsplit(":", 1)
    files = sorted(glob.glob(pat))
    step = max(1, len(files) // int(n))
    for f in files[::step][: int(n)]:
        im = cv2.imread(f)
        if im is None:
            continue
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if pad < 0:
            imgs.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR))
            continue
        h, w = im.shape[:2]
        r = min(W / w, H / h)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        can = np.full((H, W, 3), pad, np.uint8)
        x, y = (W - nw) // 2, (H - nh) // 2
        can[y:y + nh, x:x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        imgs.append(can)
a = np.stack(imgs)
np.save(out, a)
print(out, a.shape)
