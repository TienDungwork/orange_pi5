#!/usr/bin/env python3
"""ALPR CIX graphs vs FP32 ONNX (decode/NMS/assembly = ref/alpr_ref.py logic, on the flat [B,64,A]/[B,nc,A] outputs).
Validation images: samples/val_plate (158 vehicle crops, not used for any calibration), padded to 160 (last 2 repeated,
ignored in metrics).
  eval_alpr.py prep                      -> ev/plate_u8.bin, ev/attr_u8.bin, FP32 refs, ev/digit_u8.bin (crops from FP32 plate boxes)
  eval_alpr.py plate <out.bin> <B> <box_s> <box_zp> <cls_s> <cls_zp> <cls_dtype>
  eval_alpr.py digit <out.bin> <B> <box_s> <box_zp> <cls_s> <cls_zp> <cls_dtype>   (on the FP32-plate crops)
  eval_alpr.py e2e_prep <plate_out.bin> <B> <plate scales...>  -> ev/digit2_u8.bin (crops from NPU plate boxes)
  eval_alpr.py e2e <plate_out.bin> <B> <plate scales x5> <digit2_out.bin> <B2> <digit scales x5>
  eval_alpr.py attr <out.bin> <B> <s0> <z0> <dt0> <s1> <z1> <dt1> <s2> <z2> <dt2>"""
import glob, os, pickle, sys
import cv2, numpy as np, onnxruntime as ort
sys.path.insert(0, "ref")
from alpr_ref import letterbox_rgb, assemble, is_good_plate, CHARS

N_REAL, N_PAD = 158, 160
FILES = sorted(glob.glob("samples/val_plate/*"))[:N_REAL]
os.makedirs("ev", exist_ok=True)


def decode(box, cls, S, conf, nms, max_out=300):
    """box [64,A], cls [nc,A] -> dets [x1,y1,x2,y2,score,cls] in network pixels, sorted, per-class NMS."""
    A = box.shape[1]; g1 = S // 8
    an = []
    for s in (8, 16):
        g = S // s; gy, gx = np.mgrid[:g, :g]; an.append(np.stack([gx.ravel(), gy.ravel(), np.full(g * g, s)], 1))
    an = np.concatenate(an).astype(np.float64); assert len(an) == A
    best = cls.max(0); bc = cls.argmax(0)
    idx = np.nonzero(best >= conf)[0]
    dets = []
    for a in idx:
        d = []
        for k in range(4):
            v = box[k * 16:(k + 1) * 16, a].astype(np.float64); e = np.exp(v - v.max())
            d.append(float((e * np.arange(16)).sum() / e.sum()))
        x, y, s = an[a]
        dets.append([(x + 0.5 - d[0]) * s, (y + 0.5 - d[1]) * s, (x + 0.5 + d[2]) * s, (y + 0.5 + d[3]) * s,
                     float(best[a]), int(bc[a])])
    dets.sort(key=lambda t: -t[4])
    removed = [False] * len(dets); keep = []
    for i, a in enumerate(dets):
        if len(keep) >= max_out: break
        if removed[i]: continue
        for j in range(i + 1, len(dets)):
            b = dets[j]
            if removed[j] or b[5] != a[5]: continue
            ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if inter / (u + 1e-9) > nms: removed[j] = True
        keep.append(a)
    return keep


def load_det(path, B, n, nc, A, bs, bz, cs, cz, cdt):
    per = B * 64 * A + B * nc * A * np.dtype(cdt).itemsize
    raw = np.fromfile(path, np.uint8).reshape(-1, per)
    box = raw[:, :B * 64 * A].copy().view(np.int8).reshape(-1, 64, A).astype(np.float64)
    cls = raw[:, B * 64 * A:].copy().view(cdt).reshape(-1, nc, A).astype(np.float64)
    return ((box + bz) / bs)[:n], ((cls + cz) / cs)[:n]


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def cmp_dets(R, P, label, match=0.5):
    nr = sum(map(len, R)); nn = sum(map(len, P)); tp = 0; ious = []; serr = []
    for r, p in zip(R, P):
        used = set()
        for a in r:
            cand = [(iou(a, b), j) for j, b in enumerate(p) if b[5] == a[5] and j not in used]
            if cand:
                v, j = max(cand)
                if v >= match: used.add(j); tp += 1; ious.append(v); serr.append(abs(a[4] - p[j][4]))
    print(f"{label}: FP32 {nr} NPU {nn} matched {tp} | recall {tp / max(nr, 1):.4f} precision {tp / max(nn, 1):.4f} "
          f"| IoU mean {np.mean(ious):.4f} p10 {np.percentile(ious, 10):.3f} | score err {np.mean(serr):.4f}")


def ort_run(path, X, B):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outs = [s.run(None, {"images": X[i:i + B].astype(np.float32) / 255}) for i in range(0, len(X), B)]
    return [np.concatenate(z) for z in zip(*outs)]


def plate_crops(dets_per_img, imgs, lbs):
    """apply PlateRecognize steps 4-7: highest-conf box, int() truncation, exact crop (no pad), >=16x8."""
    crops, meta = [], []
    for k, (d, im, (r, left, top)) in enumerate(zip(dets_per_img, imgs, lbs)):
        if not d: meta.append(None); continue
        b = d[0]  # sorted by score desc, first wins ties
        H, W = im.shape[:2]
        x1, y1 = max(0, int((b[0] - left) / r)), max(0, int((b[1] - top) / r))
        x2, y2 = min(W, int((b[2] - left) / r)), min(H, int((b[3] - top) / r))
        if x2 - x1 < 16 or y2 - y1 < 8: meta.append(None); continue
        blob, r2, l2, t2 = letterbox_rgb(im[y1:y2, x1:x2], 256, 256)
        meta.append((len(crops), r2, l2, t2)); crops.append(blob)
    return crops, meta


def read_string(dets, r2, l2, t2):
    if not dets: return "", []
    c = [[(d[0] - l2) / r2, (d[1] - t2) / r2, (d[2] - l2) / r2, (d[3] - t2) / r2, d[4], d[5]] for d in dets]
    txt, two = assemble([(d[0], (d[1] + d[3]) / 2, d[5], d[3] - d[1]) for d in c])
    return txt, c


def pad_to(X, n):
    return np.concatenate([X, np.repeat(X[-1:], n - len(X) % n, 0)]) if len(X) % n else X


mode = sys.argv[1]
if mode == "prep":
    imgs = [cv2.imread(f) for f in FILES]
    lbs, P = [], []
    for im in imgs:
        b, r, l, t = letterbox_rgb(im, 512, 512); P.append(b); lbs.append((r, l, t))
    P = pad_to(np.stack(P), 8); P.tofile("ev/plate_u8.bin")
    box, cls = ort_run("model/plate_512_b1.onnx", P, 1)
    pdet = [decode(box[i], cls[i], 512, 0.25, 0.45) for i in range(N_REAL)]
    crops, meta = plate_crops(pdet, imgs, lbs)
    D = pad_to(np.stack(crops), 8); D.tofile("ev/digit_u8.bin")
    dbox, dcls = ort_run("model/digit_256_b1.onnx", D, 1)
    ddet = [decode(dbox[i], dcls[i], 256, 0.40, 0.45) for i in range(len(crops))]
    Aimg = pad_to(np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (240, 240), interpolation=cv2.INTER_LINEAR)
                            for im in imgs]), 4)
    Aimg.tofile("ev/attr_u8.bin")
    att = ort_run("model/car_attr_240_b1.onnx", Aimg, 1)
    pickle.dump(dict(lbs=lbs, pdet=pdet, meta=meta, ddet=ddet, att=[a[:N_REAL] for a in att], n_crops=len(crops)),
                open("ev/ref.pkl", "wb"))
    strings = [read_string(ddet[m[0]], *m[1:])[0] if m else "" for m in meta]
    print(f"prep: {N_REAL} vehicle crops, {sum(map(len, pdet))} FP32 plates, {len(crops)} plate crops, "
          f"FP32 reads good {sum(is_good_plate(s) for s in strings)}/{N_REAL}")
else:
    ref = pickle.load(open("ev/ref.pkl", "rb"))
    if mode == "plate":
        B = int(sys.argv[3]); bs, bz, cs, cz = map(float, sys.argv[4:8]); cdt = sys.argv[8]
        box, cls = load_det(sys.argv[2], B, N_REAL, 1, 5120, bs, bz, cs, cz, cdt)
        P = [decode(box[i], cls[i], 512, 0.25, 0.45) for i in range(N_REAL)]
        cmp_dets(ref["pdet"], P, f"plate b{B} (conf 0.25)")
        top = [(iou(r[0], p[0]) if r and p else 0) for r, p in zip(ref["pdet"], P) if r or p]
        print(f"   top plate (the one that is read): same-box IoU>=0.5 {np.mean(np.array(top) >= 0.5):.4f}, mean IoU {np.mean(top):.4f}")
    elif mode == "digit":
        B = int(sys.argv[3]); bs, bz, cs, cz = map(float, sys.argv[4:8]); cdt = sys.argv[8]
        n = ref["n_crops"]
        box, cls = load_det(sys.argv[2], B, n, 36, 1280, bs, bz, cs, cz, cdt)
        P = [decode(box[i], cls[i], 256, 0.40, 0.45) for i in range(n)]
        cmp_dets(ref["ddet"], P, f"digit b{B} (conf 0.40, class-aware)")
        same = good_r = good_n = chars_ok = chars_n = 0
        for m in ref["meta"]:
            if m is None: continue
            sr = read_string(ref["ddet"][m[0]], *m[1:])[0]; sn = read_string(P[m[0]], *m[1:])[0]
            same += sr == sn; good_r += is_good_plate(sr); good_n += is_good_plate(sn)
            chars_n += max(len(sr), len(sn)); chars_ok += sum(a == b for a, b in zip(sr, sn)) if len(sr) == len(sn) else 0
        print(f"   strings on {n} FP32 plate crops: identical {same}/{n} ({100 * same / n:.1f}%), per-char agreement "
              f"{100 * chars_ok / max(chars_n, 1):.1f}%, good-format FP32 {good_r} NPU {good_n}")
    elif mode == "e2e_prep":
        B = int(sys.argv[3]); bs, bz, cs, cz = map(float, sys.argv[4:8]); cdt = sys.argv[8]
        box, cls = load_det(sys.argv[2], B, N_REAL, 1, 5120, bs, bz, cs, cz, cdt)
        P = [decode(box[i], cls[i], 512, 0.25, 0.45) for i in range(N_REAL)]
        crops, meta = plate_crops(P, [cv2.imread(f) for f in FILES], ref["lbs"])
        pad_to(np.stack(crops), 8).tofile("ev/digit2_u8.bin"); pickle.dump(meta, open("ev/meta2.pkl", "wb"))
        print("e2e crops", len(crops))
    elif mode == "e2e":
        meta2 = pickle.load(open("ev/meta2.pkl", "rb"))
        B = int(sys.argv[3]); bs, bz, cs, cz = map(float, sys.argv[4:8]); cdt = sys.argv[8]
        n2 = sum(m is not None for m in meta2)
        box, cls = load_det(sys.argv[9], int(sys.argv[10]), n2, 36, 1280, *map(float, sys.argv[11:15]), sys.argv[15])
        P = [decode(box[i], cls[i], 256, 0.40, 0.45) for i in range(n2)]
        same = good_r = good_n = 0
        for mr, mn in zip(ref["meta"], meta2):
            sr = read_string(ref["ddet"][mr[0]], *mr[1:])[0] if mr else ""
            sn = read_string(P[mn[0]], *mn[1:])[0] if mn else ""
            same += sr == sn; good_r += is_good_plate(sr); good_n += is_good_plate(sn)
        print(f"end-to-end (NPU plate -> NPU digit) on {N_REAL} vehicle crops: plate string identical to FP32 "
              f"{same}/{N_REAL} ({100 * same / N_REAL:.1f}%), good-format FP32 {good_r} NPU {good_n}")
    elif mode == "attr":
        B = int(sys.argv[3]); a = sys.argv[4:]
        sizes = [30, 7, 6]; dts = [np.dtype(a[3 * k + 2]) for k in range(3)]
        per = sum(B * s * d.itemsize for s, d in zip(sizes, dts))
        raw = np.fromfile(sys.argv[2], np.uint8).reshape(-1, per); c = 0
        for k, (name, s, d) in enumerate(zip(("brand", "color", "seat"), sizes, dts)):
            q = raw[:, c:c + B * s * d.itemsize].copy().view(d).reshape(-1, s)[:N_REAL].astype(np.float64); c += B * s * d.itemsize
            v = (q + float(a[3 * k + 1])) / float(a[3 * k]); r = ref["att"][k]
            agree = (v.argmax(1) == r.argmax(1)).mean()
            pr = np.exp(r - r.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
            pv = np.exp(v - v.max(1, keepdims=True)); pv /= pv.sum(1, keepdims=True)
            print(f"attr b{B} {name:5s}: top-1 agreement {100 * agree:.1f}% | conf err mean {np.abs(pv.max(1) - pr.max(1)).mean():.3f}")
