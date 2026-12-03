"""Vehicle crops for extra calibration: frames from video/traffic_4min.mp4 (every 2 s) + samples/captures, FP32
veh_320 (conf 0.5), crop the box without padding (zero-copy style), keep >= 48 px. Writes jpgs (q95)."""
import glob, os, random, sys, cv2
sys.path.insert(0, "ref"); from alpr_ref import Yolo, ONNX
out = sys.argv[1]; random.seed(0)
veh = Yolo(os.path.join(ONNX, "veh_320_rknn.onnx"), 0.5, 0.45)
frames = []
cap = cv2.VideoCapture("video/traffic_4min.mp4"); fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
for k in range(0, n, int(fps * 2)):
    cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read()
    if ok: frames.append(("vid%05d" % k, f))
for p in sorted(glob.glob("samples/captures/*.jpg")):
    frames.append((os.path.splitext(os.path.basename(p))[0], cv2.imread(p)))
cnt = {0: 0, 1: 0}
for name, f in frames:
    H, W = f.shape[:2]
    for j, d in enumerate(veh.infer(f)):
        x1, y1, x2, y2 = max(0, int(d[0])), max(0, int(d[1])), min(W, int(d[2])), min(H, int(d[3]))
        if x2 - x1 < 48 or y2 - y1 < 48: continue
        cv2.imwrite(os.path.join(out, "%s_%d_c%d.jpg" % (name, j, d[5])), f[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95]); cnt[d[5]] += 1
print(len(frames), "frames, crops car/motorbike:", cnt)
