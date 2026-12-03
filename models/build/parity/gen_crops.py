#!/usr/bin/env python3
"""Run the server_aioc PyTorch models (FP32, CPU) over camera frames, as their pipeline does, and save:
  crops/car/*.png      bus / car / truck boxes + 5 % (attr input; 240 stretched at use)
  crops/bike/*.png     motorbike boxes (bike filter input)
  crops/helmet/*.png   top 50 % of motorbike boxes >= 64 px (helmet input; 320 letterboxed at use)
  crops/plate/*.png    plates warped straight from the 4 keypoints (digit input; 320 letterboxed at use)
  ref.json             per frame: vehicle boxes / classes / conf; per crop: the reference outputs
                       (attr probs, bike probs, helmet heads, plate keypoints + digit boxes + text)
Used for RKNN calibration stacks and as the FP32 reference of the fidelity bench (models/build/parity/README.md).

Their geometry (vd-notes/server_aioc_spec.md): vehicle 640 letterbox, conf 0.65, NMS 0.55; plate ROI = vehicle box
y2 + 10 px, expanded 30 % (15 % a side); kpt 320 letterbox, conf 0.3, keypoints conf >= 0.25 (3 suffice, 4th =
parallelogram); warp size = longest edges, upscaled to w >= 128 or h >= 40, capped 400 x 200; digit 320, conf 0.5,
NMS 0.5; helmet on the top 50 % of the motorbike box, conf 0.5 (YOLO26n NMS 0.7); bike filter 240 stretched.

usage: gen_crops.py MODELS_DIR OUT_DIR IMG [IMG ...]   (IMG may be a glob, quoted; "glob:N" takes N evenly spaced)
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_parity import load_b0  # noqa: E402
from ultralytics import YOLO  # noqa: E402

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def expand(b, W, H, pad_bottom=10, ratio=0.30):
    x1, y1, x2, y2 = b
    y2 = min(H, y2 + pad_bottom)
    w, h = x2 - x1, y2 - y1
    return [max(0, x1 - w * ratio / 2), max(0, y1 - h * ratio / 2), min(W, x2 + w * ratio / 2), min(H, y2 + h * ratio / 2)]


def warp_plate(img, k):
    """k [4,3] TL TR BR BL (x, y, conf) in img pixels -> warped RGB or None"""
    good = k[:, 2] >= 0.25
    if good.sum() < 3:
        return None
    p = k[:, :2].astype(np.float32).copy()
    if good.sum() == 3:  # parallelogram completion: missing = a + c - b (its two neighbours minus the opposite)
        m = int(np.where(~good)[0][0])
        a, b, c = p[(m - 1) % 4], p[(m + 2) % 4], p[(m + 1) % 4]
        p[m] = a + c - b
    w = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3]))
    h = max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1]))
    if w < 4 or h < 2:
        return None
    s = 1.0
    if w < 128 and h < 40:
        s = max(128 / w, 40 / h)
    w, h = w * s, h * s
    c = min(1.0, 400 / w, 200 / h)
    w, h = int(round(w * c)), int(round(h * c))
    M = cv2.getPerspectiveTransform(p, np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def assemble(boxes):
    """their char_assembler: [(cls, conf, x1, y1, x2, y2)] -> text"""
    boxes = sorted(boxes, key=lambda b: -b[1])
    kept = []
    for b in boxes:
        ok = True
        for k in kept:
            ix = max(0, min(b[4], k[4]) - max(b[2], k[2])); iy = max(0, min(b[5], k[5]) - max(b[3], k[3]))
            inter = ix * iy
            u = (b[4] - b[2]) * (b[5] - b[3]) + (k[4] - k[2]) * (k[5] - k[3]) - inter
            if u > 0 and inter / u > 0.40:
                ok = False; break
        if ok:
            kept.append(b)
    if len(kept) <= 1:
        return "".join(CHARS[int(b[0])] for b in sorted(kept, key=lambda b: (b[2] + b[4]) / 2))
    cx = np.array([(b[2] + b[4]) / 2 for b in kept]); cy = np.array([(b[3] + b[5]) / 2 for b in kept])
    avg_h = np.mean([b[5] - b[3] for b in kept])
    if np.var(cx) <= 1e-6:
        a, c = 0.0, cy.mean()
    else:
        a, c = np.polyfit(cx, cy, 1)
    res = cy - (a * cx + c)
    spread = res.max() - res.min()
    order = lambda idx: sorted(idx, key=lambda i: cx[i])  # noqa: E731
    if spread / avg_h > 0.50:
        split = (res.min() + res.max()) / 2
        top = order([i for i in range(len(kept)) if res[i] <= split])
        bot = order([i for i in range(len(kept)) if res[i] > split])
        idx = top + bot
    else:
        idx = order(range(len(kept)))
    return "".join(CHARS[int(kept[i][0])] for i in idx)


def main():
    mdir, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = []
    for spec in sys.argv[3:]:
        pat, n = (spec.rsplit(":", 1) + [None])[:2] if spec.rsplit(":", 1)[-1].isdigit() else (spec, None)
        fs = sorted(glob.glob(pat))
        if n:
            fs = fs[::max(1, len(fs) // int(n))][: int(n)]
        files += fs
    for d in ("car", "bike", "helmet", "plate"):
        (out / "crops" / d).mkdir(parents=True, exist_ok=True)
    gen, att, vio = mdir / "vehicle/general", mdir / "vehicle/att", mdir / "vehicle/violation"
    veh = YOLO(str(gen / "vehicle_n_best.pt"))
    kpt = YOLO(str(gen / "keypoint_plate_yolo11n_320.pt"))
    dig = YOLO(str(gen / "digit_e201_yl11s.pt"))
    hel = YOLO(str(next(vio.glob("helmet_yolo26n_*.pt"))))
    attr = [load_b0(att / f"{h}_b0_last.pt") for h in ("brand", "color", "seat")]
    bike = load_b0(vio / "bad_good_bike_b0.pt")
    mean = torch.tensor(attr[0][3]).view(1, 3, 1, 1); std = torch.tensor(attr[0][4]).view(1, 3, 1, 1)

    def b0(models, rgb):
        x = torch.from_numpy(cv2.resize(rgb, (240, 240), interpolation=cv2.INTER_LINEAR)).float().div(255)
        x = (x.permute(2, 0, 1)[None] - mean) / std
        with torch.no_grad():
            return [torch.softmax(m(x), 1)[0].numpy().round(5).tolist() for m in models]

    ref = {"frames": [], "labels": {"brand": attr[0][1], "color": attr[1][1], "seat": attr[2][1], "bike": bike[1],
                                    "vehicle": veh.names, "helmet": hel.names}}
    n = {"car": 0, "bike": 0, "helmet": 0, "plate": 0}
    for fi, f in enumerate(files):
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = veh.predict(bgr, imgsz=640, conf=0.65, iou=0.55, verbose=False)[0]
        fr = {"file": f, "w": W, "h": H, "vehicles": []}
        for b, c, s in zip(r.boxes.xyxy.numpy(), r.boxes.cls.numpy(), r.boxes.conf.numpy()):
            cls = veh.names[int(c)]
            v = {"box": [round(float(x), 1) for x in b], "cls": cls, "conf": round(float(s), 4)}
            x1, y1, x2, y2 = b
            bw, bh = x2 - x1, y2 - y1
            if cls in ("car", "bus", "truck") and min(bw, bh) >= 48:
                e = [max(0, x1 - .05 * bw), max(0, y1 - .05 * bh), min(W, x2 + .05 * bw), min(H, y2 + .05 * bh)]
                crop = rgb[int(e[1]):int(e[3]), int(e[0]):int(e[2])]
                name = f"car/{n['car']:05d}.png"; n["car"] += 1
                cv2.imwrite(str(out / "crops" / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                v["attr"] = {"crop": name, "probs": b0([a[0] for a in attr], crop)}
            if cls == "motobike" and min(bw, bh) >= 48:
                crop = rgb[int(y1):int(y2), int(x1):int(x2)]
                name = f"bike/{n['bike']:05d}.png"; n["bike"] += 1
                cv2.imwrite(str(out / "crops" / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                v["bike"] = {"crop": name, "probs": b0([bike[0]], crop)[0]}
                if bw >= 64 and bh >= 64:
                    top = rgb[int(y1):int(y1 + bh / 2), int(x1):int(x2)]
                    hname = f"helmet/{n['helmet']:05d}.png"; n["helmet"] += 1
                    cv2.imwrite(str(out / "crops" / hname), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
                    hr = hel.predict(cv2.cvtColor(top, cv2.COLOR_RGB2BGR), imgsz=320, conf=0.5, iou=0.7, verbose=False)[0]
                    v["helmet"] = {"crop": hname, "heads": [
                        {"cls": hel.names[int(hc)], "conf": round(float(hs), 4), "box": [round(float(q), 1) for q in hb]}
                        for hb, hc, hs in zip(hr.boxes.xyxy.numpy(), hr.boxes.cls.numpy(), hr.boxes.conf.numpy())]}
            # plate (their pipeline skips trucks; we read every class)
            e = expand([x1, y1, x2, y2], W, H)
            if e[2] - e[0] >= 32 and e[3] - e[1] >= 32:
                roi = bgr[int(e[1]):int(e[3]), int(e[0]):int(e[2])]
                kr = kpt.predict(roi, imgsz=320, conf=0.3, verbose=False)[0]
                if len(kr.boxes):
                    j = int(kr.boxes.conf.argmax())
                    k = kr.keypoints.data[j].numpy()  # [4,3] in roi px
                    wp = warp_plate(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), k)
                    pv = {"conf": round(float(kr.boxes.conf[j]), 4),
                          "kpts": [[round(float(q[0] + e[0]), 1), round(float(q[1] + e[1]), 1), round(float(q[2]), 3)] for q in k]}
                    if wp is not None:
                        name = f"plate/{n['plate']:05d}.png"; n["plate"] += 1
                        cv2.imwrite(str(out / "crops" / name), cv2.cvtColor(wp, cv2.COLOR_RGB2BGR))
                        dr = dig.predict(cv2.cvtColor(wp, cv2.COLOR_RGB2BGR), imgsz=320, conf=0.5, iou=0.5, verbose=False)[0]
                        chars = [(float(c2), float(s2), *map(float, b2)) for b2, c2, s2 in
                                 zip(dr.boxes.xyxy.numpy(), dr.boxes.cls.numpy(), dr.boxes.conf.numpy())]
                        pv.update({"crop": name, "text": assemble(chars),
                                   "chars": [[CHARS[int(c[0])], round(c[1], 4), *[round(q, 1) for q in c[2:]]] for c in chars]})
                    v["plate"] = pv
            fr["vehicles"].append(v)
        ref["frames"].append(fr)
        if fi % 50 == 0:
            print(f"{fi}/{len(files)} {n}", flush=True)
    (out / "ref.json").write_text(json.dumps(ref, ensure_ascii=False))
    print("done", n)


if __name__ == "__main__":
    main()
