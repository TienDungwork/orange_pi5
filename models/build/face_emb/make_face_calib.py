"""ArcFace calibration set: detect faces with SCRFD (insightface det_10g.onnx), align to 112 with the ArcFace 5-point
template (same norm_crop as face-engine), preprocess (x-127.5)/127.5 RGB NCHW float32."""
import glob, sys, cv2, numpy as np, onnxruntime as ort
det_path, out, imgs = sys.argv[1], sys.argv[2], sys.argv[3:]
sess = ort.InferenceSession(det_path, providers=["CPUExecutionProvider"]); iname = sess.get_inputs()[0].name
DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
def detect(img, size=640, thr=0.5):
    h, w = img.shape[:2]; r = min(size / h, size / w); nh, nw = int(h * r), int(w * r)
    can = np.zeros((size, size, 3), np.uint8); can[:nh, :nw] = cv2.resize(img, (nw, nh))
    blob = cv2.dnn.blobFromImage(can, 1 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
    outs = sess.run(None, {iname: blob}); res = []
    for k, s in enumerate((8, 16, 32)):
        sc, bb, kp = outs[k].reshape(-1), outs[k + 3].reshape(-1, 4) * s, outs[k + 6].reshape(-1, 10) * s
        g = size // s; cy, cx = np.mgrid[:g, :g]; ctr = np.stack([cx, cy], -1).reshape(-1, 2).astype(np.float32) * s
        ctr = np.repeat(ctr, 2, 0)
        for i in np.where(sc >= thr)[0]:
            x1, y1 = ctr[i] - bb[i, :2]; x2, y2 = ctr[i] + bb[i, 2:]
            res.append((sc[i], np.array([x1, y1, x2, y2]) / r, (kp[i].reshape(5, 2) + ctr[i]) / r))
    res.sort(key=lambda t: -t[0]); keep = []
    for t in res:
        if all(max(0, min(t[1][2], u[1][2]) - max(t[1][0], u[1][0])) * max(0, min(t[1][3], u[1][3]) - max(t[1][1], u[1][1])) <
               0.4 * (t[1][2] - t[1][0]) * (t[1][3] - t[1][1]) for u in keep): keep.append(t)
    return keep
crops = []
for p in imgs:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None: continue
    for sc, b, kps in detect(img):
        if b[2] - b[0] < 32: continue
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), DST)
        crops.append(cv2.warpAffine(img, M, (112, 112), borderValue=0))
print("faces", len(crops))
X = np.stack([cv2.dnn.blobFromImage(c, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)[0] for c in crops]).astype(np.float32)
np.random.seed(0); X = X[np.random.permutation(len(X))[:512]]
np.save(out, X); print(out, X.shape, X.min(), X.max())
