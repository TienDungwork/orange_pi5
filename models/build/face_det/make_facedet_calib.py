"""Calibration for the crop-stage face detector: person upper-body crops around SCRFD faces (+ some full frames),
letterboxed (centred, black) to SxS, RGB float [0,1] NHWC."""
import random, sys, cv2, numpy as np, onnxruntime as ort
det, S, out, imgs = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
sess = ort.InferenceSession(det, providers=["CPUExecutionProvider"]); iname = sess.get_inputs()[0].name
def faces(img, size=640, thr=0.5):
    h, w = img.shape[:2]; r = min(size / h, size / w); nh, nw = int(h * r), int(w * r)
    can = np.zeros((size, size, 3), np.uint8); can[:nh, :nw] = cv2.resize(img, (nw, nh))
    o = sess.run(None, {iname: cv2.dnn.blobFromImage(can, 1 / 128.0, (size, size), (127.5,) * 3, swapRB=True)}); res = []
    for k, s in enumerate((8, 16, 32)):
        sc, bb = o[k].reshape(-1), o[k + 3].reshape(-1, 4) * s; g = size // s
        cy, cx = np.mgrid[:g, :g]; ctr = np.repeat(np.stack([cx, cy], -1).reshape(-1, 2).astype(np.float32) * s, 2, 0)
        for i in np.where(sc >= thr)[0]:
            res.append(np.concatenate([ctr[i] - bb[i, :2], ctr[i] + bb[i, 2:]]) / r)
    return res
def lb(im):
    h, w = im.shape[:2]; r = min(S / h, S / w); nh, nw = max(1, round(h * r)), max(1, round(w * r))
    c = np.zeros((S, S, 3), np.float32); y0, x0 = (S - nh) // 2, (S - nw) // 2
    c[y0:y0 + nh, x0:x0 + nw] = cv2.cvtColor(cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) / 255.0
    return c
random.seed(0); X = []
for p in imgs:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None: continue
    H, Wd = img.shape[:2]
    for f in faces(img):
        fw, fh = f[2] - f[0], f[3] - f[1]
        if fw < 16: continue
        cx = (f[0] + f[2]) / 2; s = random.uniform(2.5, 4.0)
        x1, x2 = int(max(0, cx - fw * s)), int(min(Wd, cx + fw * s))
        y1, y2 = int(max(0, f[1] - fh * 0.8)), int(min(H, f[1] + fh * random.uniform(3.0, 6.0)))
        if x2 - x1 > 8 and y2 - y1 > 8: X.append(lb(img[y1:y2, x1:x2]))
    if random.random() < 0.08: X.append(lb(img))
random.shuffle(X); X = np.stack(X[:480]).astype(np.float32)
np.save(out, X); print(out, X.shape)
