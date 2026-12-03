"""Detector accuracy vs a FP32 reference (DFL-cut YOLO11 graphs: box [1,64,A] DFL logits + cls [1,C,A] sigmoid).
  ref:  deteval.py ref REF.onnx W H "jpg glob" OUT.npz [classes]   (onnxruntime FP32, the pi6-size reference)
  run:  deteval.py run MODEL(.onnx|.rknn) W H REF.npz [classes]   (onnx -> onnxruntime FP32, rknn -> rknnlite NPU)
Prints recall / precision vs the reference boxes (IoU >= 0.5, conf >= 0.35, NMS 0.45), overall and for small boxes
(short side < 48 px in the 1920-wide frame)."""
import glob, sys
import cv2
import numpy as np

CONF, NMS = 0.35, 0.45


def letterbox(im, W, H):
    h, w = im.shape[:2]
    r = min(W / w, H / h)
    nw, nh = round(w * r), round(h * r)
    can = np.zeros((H, W, 3), np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    can[y:y + nh, x:x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return can, r, x, y


def anchors(W, H):
    pts = []
    for s in (8, 16, 32):
        gy, gx = np.mgrid[0:H // s, 0:W // s]
        pts.append(np.stack([(gx.ravel() + .5) * s, (gy.ravel() + .5) * s, np.full(gx.size, s)], 1))
    return np.concatenate(pts)


def decode(box, cls, W, H, r, px, py, iw, ih, keep):
    A = anchors(W, H)
    cls = cls[keep] if keep is not None else cls
    sc = cls.max(0)
    c = cls.argmax(0)
    m = sc >= CONF
    if not m.any():
        return np.zeros((0, 6))
    b = box[:, m].reshape(4, 16, -1)
    e = np.exp(b - b.max(1, keepdims=True))
    d = (e / e.sum(1, keepdims=True) * np.arange(16)[None, :, None]).sum(1)  # [4, n] l t r b
    a = A[m]
    x1 = (a[:, 0] - d[0] * a[:, 2] - px) / r
    y1 = (a[:, 1] - d[1] * a[:, 2] - py) / r
    x2 = (a[:, 0] + d[2] * a[:, 2] - px) / r
    y2 = (a[:, 1] + d[3] * a[:, 2] - py) / r
    bx = np.stack([x1, y1, x2, y2], 1).clip(0, [iw, ih, iw, ih])
    out = []
    for k in np.unique(c[m]):
        sel = np.where(c[m] == k)[0]
        bs = bx[sel]
        idx = cv2.dnn.NMSBoxes(np.c_[bs[:, :2], bs[:, 2:] - bs[:, :2]].tolist(), sc[m][sel].tolist(), CONF, NMS)
        for i in np.array(idx).ravel():
            out.append([*bx[sel[i]], sc[m][sel[i]], k])
    return np.array(out) if out else np.zeros((0, 6))


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def runner(path):
    if path.endswith(".onnx"):
        import onnxruntime as ort
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        return lambda x: s.run(None, {name: (x[None].astype(np.float32) / 255.0)})
    from rknnlite.api import RKNNLite
    r = RKNNLite(verbose=False)
    assert r.load_rknn(path) == 0 and r.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
    return lambda x: r.inference(inputs=[x[None]], data_format="nhwc")


def detect(path, W, H, files, keep):
    f = runner(path)
    res = []
    for fn in files:
        im = cv2.cvtColor(cv2.imread(fn), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (1920, round(im.shape[0] * 1920 / im.shape[1])))  # engine frames are <= 1080p
        lb, r, px, py = letterbox(im, W, H)
        o = f(lb)
        o = sorted(o, key=lambda t: -t.shape[1] if t.ndim == 3 else 0)
        box = [t for t in o if t.shape[1] == 64][0][0].astype(np.float32)
        cls = [t for t in o if t.shape[1] != 64][0][0].astype(np.float32)
        res.append(decode(box, cls, W, H, r, px, py, im.shape[1], im.shape[0], keep))
    return res


mode = sys.argv[1]
keep = None
if mode == "ref":
    _, _, path, W, H, pat, out = sys.argv[:7]
    keep = [int(x) for x in sys.argv[7].split(",")] if len(sys.argv) > 7 else None
    files = sorted(glob.glob(pat))
    res = detect(path, int(W), int(H), files, keep)
    np.savez(out, files=np.array(files), **{f"d{i}": d for i, d in enumerate(res)})
    print("ref", len(files), "frames", sum(len(d) for d in res), "boxes")
else:
    _, _, path, W, H, ref = sys.argv[:6]
    keep = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else None
    z = np.load(ref)
    files = list(z["files"])
    res = detect(path, int(W), int(H), files, keep)
    tp = fp = fn = tps = fns = 0
    B = [[0, 0], [0, 0], [0, 0]]
    for i, d in enumerate(res):
        g = z[f"d{i}"]
        small = (np.minimum(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]) < 48) if len(g) else np.zeros(0, bool)
        if len(g) and len(d):
            m = iou(g[:, :4], d[:, :4])
            hit_g = np.zeros(len(g), bool); hit_d = np.zeros(len(d), bool)
            for gi, di in sorted(zip(*np.where(m >= 0.5)), key=lambda t: -m[t]):
                if not hit_g[gi] and not hit_d[di] and g[gi, 5] == d[di, 5]:
                    hit_g[gi] = hit_d[di] = True
        else:
            hit_g = np.zeros(len(g), bool); hit_d = np.zeros(len(d), bool)
        tp += hit_g.sum(); fn += (~hit_g).sum(); fp += (~hit_d).sum()
        tps += (hit_g & small).sum(); fns += (~hit_g & small).sum()
        hh = (g[:, 3] - g[:, 1]) if len(g) else np.zeros(0)
        for k, (lo, hi) in enumerate(((0, 64), (64, 128), (128, 1e9))):
            sel = (hh >= lo) & (hh < hi)
            B[k][0] += (hit_g & sel).sum(); B[k][1] += sel.sum()
    print("%-50s recall %.3f  precision %.3f  small-recall %.3f (ref %d boxes, %d small)" % (
        path.split("/")[-1], tp / max(1, tp + fn), tp / max(1, tp + fp), tps / max(1, tps + fns), tp + fn, tps + fns))
    print("    recall by box height (1080p px): <64 %.2f (n=%d) | 64-128 %.2f (n=%d) | >=128 %.2f (n=%d)" % tuple(
        x for b in B for x in (b[0] / max(1, b[1]), b[1])))
