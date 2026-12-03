"""Reference (FP32, onnxruntime) re-implementation of the pi5 ALPR pre/post-processing.

Mirrors (see ALPR_SPEC.md for file:line on pi5):
  letterbox_rgb      <- plate-engine-box/app/utils/helpers.py:31-68
  decode/NMS         <- plate-engine-box/native/rk_engine.cpp:65-114,193-237
  PlateRecognize     <- plate-engine-box/app/core/architecture/plate_recognize.py:62-106
  assemble/is_good   <- plate-engine-box/app/utils/plate_format.py
  car_attr           <- plate-engine-box/plate_service/car_attr.py

Usage:
  python -I alpr_ref.py plate <vehicle_crop images...>      # plate + digit + assemble
  python -I alpr_ref.py veh <full frames...>                  # vehicle detector
  python -I alpr_ref.py attr <vehicle crops...>               # car attribute
"""
import os
import string
import sys

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "..", "onnx")
CHARS = string.digits + string.ascii_uppercase
PLATE_STYLES = ["NNCNNNNN", "NNCNNNNNN", "CCNNNN", "NNCNNNN", "NNCCNNNN", "NNCCNNNNN"]
VEH_NAMES = ["car", "motorbike"]


def letterbox_rgb(im, w, h, pad=114):
    ih, iw = im.shape[:2]
    r = min(w / iw, h / ih)
    nw, nh = int(round(iw * r)), int(round(ih * r))
    top, left = (h - nh) // 2, (w - nw) // 2
    buf = np.full((h, w, 3), pad, np.uint8)
    buf[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    buf[top:top + nh, left:left + nw] = cv2.cvtColor(buf[top:top + nh, left:left + nw],
                                                     cv2.COLOR_BGR2RGB)
    return buf, r, left, top


class Yolo:
    """YOLO11 split-head ONNX: per level [box(1,64,h,w), cls(1,nc,h,w) sigmoided, (sum)]."""

    def __init__(self, path, conf, nms, max_out=300):
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        i = self.s.get_inputs()[0]
        self.h, self.w = i.shape[2], i.shape[3]
        outs = self.s.get_outputs()
        self.npb = 3 if (len(outs) % 3 == 0 and outs[2].shape[1] == 1) else 2
        self.conf, self.nms, self.max_out = conf, nms, max_out

    def infer(self, img_bgr):
        blob, r, dw, dh = letterbox_rgb(img_bgr, self.w, self.h)
        x = blob.astype(np.float32).transpose(2, 0, 1)[None] / 255.0   # mean 0, std 255
        outs = self.s.run(None, {"images": x})
        dets = []
        for b in range(len(outs) // self.npb):
            box, cls = outs[b * self.npb][0], outs[b * self.npb + 1][0]
            reg_max = box.shape[0] // 4
            gh, gw = cls.shape[1:]
            stride = self.h / gh
            best = cls.max(0)
            bc = cls.argmax(0)
            ys, xs = np.nonzero(best >= self.conf)
            for y, xg in zip(ys, xs):
                d = []
                for k in range(4):
                    v = box[k * reg_max:(k + 1) * reg_max, y, xg].astype(np.float64)
                    e = np.exp(v - v.max())
                    d.append(float((e * np.arange(reg_max)).sum() / e.sum()))
                dets.append([(xg + 0.5 - d[0]) * stride, (y + 0.5 - d[1]) * stride,
                             (xg + 0.5 + d[2]) * stride, (y + 0.5 + d[3]) * stride,
                             float(best[y, xg]), int(bc[y, xg])])
        dets.sort(key=lambda t: -t[4])
        removed = [False] * len(dets)
        keep = []
        for i, a in enumerate(dets):
            if len(keep) >= self.max_out:
                break
            if removed[i]:
                continue
            for j in range(i + 1, len(dets)):
                bb = dets[j]
                if removed[j] or bb[5] != a[5]:
                    continue
                ix = max(0., min(a[2], bb[2]) - max(a[0], bb[0]))
                iy = max(0., min(a[3], bb[3]) - max(a[1], bb[1]))
                inter = ix * iy
                u = (a[2] - a[0]) * (a[3] - a[1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
                if inter / (u + 1e-9) > self.nms:
                    removed[j] = True
            keep.append([(a[0] - dw) / r, (a[1] - dh) / r, (a[2] - dw) / r, (a[3] - dh) / r,
                         a[4], a[5]])
        return keep


def is_good_plate(p):
    return bool(p) and any(len(p) == len(s) and all(
        (c == "N" and q.isdigit()) or (c == "C" and q.isalpha()) for c, q in zip(s, p))
        for s in PLATE_STYLES)


def assemble(dets):
    """dets: list (x_left, y_center, class_id, height)"""
    if not dets:
        return "", False
    xs = np.array([d[0] for d in dets], float)
    ys = np.array([d[1] for d in dets], float)
    cid = [d[2] for d in dets]
    ch = np.median(np.array([d[3] for d in dets], float))
    if len(dets) >= 2 and xs.max() > xs.min():
        m, b = np.polyfit(xs, ys, 1)
        resid = ys - (m * xs + b)
    else:
        resid = ys - ys.mean()
    two = len(dets) >= 4 and (resid.max() - resid.min()) > 0.6 * ch
    if two:
        thr = (resid.min() + resid.max()) / 2
        top = sorted([(xs[i], cid[i]) for i in range(len(dets)) if resid[i] < thr])
        bot = sorted([(xs[i], cid[i]) for i in range(len(dets)) if resid[i] >= thr])
        seq = [c for _, c in top] + [c for _, c in bot]
    else:
        seq = [c for _, c in sorted(zip(xs, cid), key=lambda t: t[0])]
    return "".join(CHARS[int(c)] for c in seq), bool(two)


class PlateReader:
    def __init__(self):
        self.plate = Yolo(os.path.join(ONNX, "plate_512_rknn.onnx"), 0.25, 0.45)
        self.digit = Yolo(os.path.join(ONNX, "digit_256_rknn.onnx"), 0.40, 0.45)

    def read(self, img):
        H, W = img.shape[:2]
        out = {"plate": "", "good": False, "two_line": False, "plate_conf": 0.0, "plate_box": None}
        p = self.plate.infer(img)
        if not p:
            return out
        b = max(p, key=lambda t: t[4])          # highest conf (np.argmax -> first max)
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(W, int(b[2])), min(H, int(b[3]))
        out["plate_conf"], out["plate_box"] = round(b[4], 4), [x1, y1, x2, y2]
        if x2 - x1 < 16 or y2 - y1 < 8:
            return out
        c = self.digit.infer(img[y1:y2, x1:x2])
        if not c:
            return out
        txt, two = assemble([(d[0], (d[1] + d[3]) / 2, d[5], d[3] - d[1]) for d in c])
        out.update(plate=txt, two_line=two, good=is_good_plate(txt),
                   chars=[(CHARS[d[5]], round(d[4], 4)) for d in c])
        return out


def main():
    mode, files = sys.argv[1], sys.argv[2:]
    if mode == "plate":
        rd = PlateReader()
        n_good = 0
        for f in files:
            im = cv2.imread(f)
            if im is None:
                continue
            r = rd.read(im)
            n_good += r["good"]
            print("%-50s %-10s good=%d two=%d pconf=%.3f box=%s" % (
                os.path.basename(f), r["plate"], r["good"], r["two_line"], r["plate_conf"], r["plate_box"]))
        print("good %d / %d" % (n_good, len(files)))
    elif mode == "veh":
        m = Yolo(os.path.join(ONNX, "veh_320_rknn.onnx"), 0.35, 0.45)
        for f in files:
            d = m.infer(cv2.imread(f))
            print(os.path.basename(f), [(VEH_NAMES[t[5]], round(t[4], 2), [int(v) for v in t[:4]]) for t in d])
    elif mode == "attr":
        s = ort.InferenceSession(os.path.join(ONNX, "car_attribute_v1.onnx"), providers=["CPUExecutionProvider"])
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        from json import load
        lab = load(open(os.path.join(HERE, "..", "src", "hq-traffic", "ai_api", "attr_labels.json")))
        for f in files:
            rgb = cv2.resize(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), (240, 240),
                             interpolation=cv2.INTER_LINEAR)
            x = ((rgb.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
            res = []
            for name, logit in zip(("brand", "color", "seat"), s.run(None, {"images": x})):
                v = logit[0]
                e = np.exp(v - v.max())
                p = e / e.sum()
                res.append("%s=%s(%.2f)" % (name, lab[name + "_classes"][int(p.argmax())], p.max()))
            print(os.path.basename(f), " ".join(res))


if __name__ == "__main__":
    main()
