#!/usr/bin/env python3
"""Synthesise the C2 replay scenario (zone / counting / people / vehicle / plate rules): <out>/config.json + engine.jsonl.
Deterministic (seeded). Tracks churn (ID switches, class flips, held boxes, low-score dips, tracks lost and GC'd).

Models as routed in 2026-10-23 (R1, docs/ARCHITECTURE.md 2.1): coco6_det person only, vehicle_det car / motorbike (no
bus / truck / bicycle), fire_smoke a frame-stage model (every processed frame, up to 15 fps). No head_det: the door
camera's face functions use the coco6 person boxes (the fallback), like the Python runner.

Camera 5 (people, coco6 person boxes, 10 fps): intrusion, loitering, crowd_count, line_cross (+ wrong way), staff_absent,
  queue, heatmap, person_down, fire_smoke (fire / smoke boxes on most frames of a burst).
Camera 6 (vehicles, vehicle_det, 15 fps): plate_recognition (zone, alert_on all) + plate_recognition (whole frame,
  blacklist), vehicle_access (line, overstay), illegal_parking, vehicle_detect, speed (read_plate), parking_occupancy,
  line_cross on vehicle classes. Plate reads (noisy text, area, box), vehicle attrs, attrs without cls. ID switches,
  and for a moment a second (motorbike) track on a car (one vehicle, two class tracks -> IoU link).
Camera 7 (door, person boxes + faces, 10 fps): tailgating + face_recognition.

    python core/tools/gen_scenario_c2.py OUT_DIR [--seconds 300] [--scale 1]
--scale multiplies the number of simultaneous tracks (soak runs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random

import numpy as np

T0 = 1_760_000_000_000
DIM = 16


def unit(rng):
    v = rng.normal(size=DIM)
    return v / np.linalg.norm(v)


def poly(x0, y0, x1, y1):
    return [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]


LETTERS = "ABCDEFGHKLMNPSTUVXYZ"


def plate_text(rnd):
    style = rnd.choice(["NNCNNNNN", "NNCNNNNN", "NNCNNNN", "NNCCNNNNN"])
    return "".join(rnd.choice("0123456789") if s == "N" else rnd.choice(LETTERS) for s in style)


def noisy(text, rnd, p):
    out = list(text)
    if rnd.random() < p:
        i = rnd.randrange(len(out))
        out[i] = rnd.choice("0123456789OIBDS")
    s = "".join(out)
    if rnd.random() < 0.1:
        s = s[:3] + "-" + s[3:6] + "." + s[6:]
    if rnd.random() < 0.05:
        s = s[:4]  # too short: ignored
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=int, default=300)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    rng = np.random.default_rng(a.seed)

    emps, base = [], {}
    for i in range(4):
        v = unit(rng)
        base[200 + i] = v
        emps.append({"id": 200 + i, "name": f"NV {i}", "code": f"C{i}", "department": "Kho",
                     "category": ["staff", "staff", "vip", "blacklist"][i], "embeddings": [v.round(6).tolist()]})
    plates_known = [plate_text(rnd) for _ in range(30)]
    plates_cfg = [{"plate": plates_known[i], "list": "black" if i % 7 == 0 else "white", "owner": f"Chủ {i}"}
                  for i in range(0, 30, 3)]

    models = [
        {"id": "coco6_det", "type": "yolo_det", "stage": "frame", "files": {"8": "coco.cix"}, "fps_max": 15,
         "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"], "provides": ["detect:person"],
         "cost_ms": 2.15},
        {"id": "vehicle_det", "type": "yolo_det", "stage": "frame", "files": {"8": "veh.cix"}, "fps_max": 20,
         "classes": ["car", "motorbike"], "provides": ["detect:car", "detect:motorbike"], "cost_ms": 2.5},
        {"id": "plate_det", "type": "plate_det", "stage": "crop", "crop_of": ["car", "motorbike"],
         "files": {"1": "pd.cix"}, "classes": ["plate"], "provides": ["plate:detect"]},
        {"id": "plate_ocr", "type": "plate_ocr", "stage": "crop", "after": "plate_det", "files": {"1": "po.cix"},
         "provides": ["plate:read"]},
        {"id": "vattr", "type": "vehicle_attr", "stage": "crop", "crop_of": ["car"], "files": {"1": "va.cix"},
         "provides": ["vehicle:attr"]},
        {"id": "fire_smoke", "type": "yolo_det", "stage": "frame", "fps_max": 15, "files": {"4": "fs.cix"},
         "classes": ["fire", "smoke"], "provides": ["detect:fire", "detect:smoke"]},
        {"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"],
         "provides": ["face:detect"], "files": {"1": "f.cix"}},
        {"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "output": {"dim": DIM},
         "provides": ["face:embed"], "files": {"1": "e.cix"}},
    ]
    zone_a = poly(0.05, 0.1, 0.45, 0.9)
    road = poly(0.2, 0.25, 0.8, 0.75)
    lot = poly(0.82, 0.1, 0.99, 0.9)
    rules = [
        {"id": 51, "camera_id": 5, "type": "intrusion", "config": {"polygon": zone_a, "min_duration_s": 1, "notify": True,
                                                                   "cooldown_s": 10}},
        {"id": 52, "camera_id": 5, "type": "loitering", "config": {"polygon": zone_a, "dwell_s": 8}},
        {"id": 53, "camera_id": 5, "type": "crowd_count", "config": {"polygon": poly(0, 0, 1, 1), "max_count": 3,
                                                                     "sustain_s": 3, "cooldown_s": 20}},
        {"id": 54, "camera_id": 5, "type": "line_cross", "config": {"line": [[0.5, 0.0], [0.5, 1.0]], "cooldown_s": 2,
                                                                    "track_cooldown_s": 20}},
        {"id": 55, "camera_id": 5, "type": "line_cross", "config": {"line": [[0.0, 0.5], [1.0, 0.5]],
                                                                    "direction": "a_to_b", "wrong_way": True}},
        {"id": 56, "camera_id": 5, "type": "staff_absent", "config": {"polygon": poly(0.55, 0.1, 0.75, 0.4),
                                                                      "absent_s": 20, "present_s": 3}},
        {"id": 57, "camera_id": 5, "type": "queue", "config": {"polygon": poly(0.55, 0.5, 0.95, 0.95), "max_people": 2,
                                                               "sustain_s": 5, "max_wait_s": 15, "cooldown_s": 30}},
        {"id": 58, "camera_id": 5, "type": "heatmap", "config": {}},
        {"id": 59, "camera_id": 5, "type": "person_down", "config": {"min_down_s": 3}},
        {"id": 60, "camera_id": 5, "type": "fire_smoke", "config": {"min_frames": 3, "window_s": 3}},
        {"id": 61, "camera_id": 6, "type": "plate_recognition", "config": {"polygon": road, "alert_on": "all",
                                                                           "min_reads": 3}},
        {"id": 62, "camera_id": 6, "type": "plate_recognition", "config": {"alert_on": "blacklist",
                                                                           "classes": ["car"]}},
        {"id": 63, "camera_id": 6, "type": "vehicle_access", "config": {"line": [[0.0, 0.6], [1.0, 0.6]],
                                                                        "max_stay_h": 0.01}},
        {"id": 64, "camera_id": 6, "type": "illegal_parking", "config": {"polygon": lot, "dwell_s": 20}},
        {"id": 65, "camera_id": 6, "type": "vehicle_detect", "config": {"polygon": road, "cooldown_s": 5}},
        {"id": 66, "camera_id": 6, "type": "speed", "config": {"polygon": road, "distance_m": 20,
                                                               "speed_limit_kmh": 30, "read_plate": True}},
        {"id": 67, "camera_id": 6, "type": "parking_occupancy", "config": {"polygon": lot, "capacity": 2,
                                                                           "min_stay_s": 5, "sustain_s": 5}},
        {"id": 68, "camera_id": 6, "type": "line_cross", "config": {"line": [[0.0, 0.4], [1.0, 0.4]],
                                                                    "classes": ["car", "motorbike"]}},
        {"id": 71, "camera_id": 7, "type": "tailgating", "config": {"line": [[0.0, 0.5], [1.0, 0.5]], "window_s": 3,
                                                                    "decide_wait_s": 4, "similarity": 0.55}},
        {"id": 72, "camera_id": 7, "type": "face_recognition", "config": {"alert_on": "all", "similarity": 0.55}},
    ]
    for r in rules:
        r["is_enabled"] = True
    cams = [{"id": c, "code": f"c{c}", "name": f"Cam {c}", "rtsp_url": f"rtsp://127.0.0.1:8554/restream/c{c}",
             "is_active": True, "codec": "h264", "width": 1920, "height": 1080} for c in (5, 6, 7)]
    cfg = {"version": 21, "cameras": cams, "rules": rules, "models": models, "employees": emps, "plates": plates_cfg,
           "settings": {"events": {"image": "overview"}}}
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)

    fps = {"5": 10, "6": 15, "7": 10}
    tracks = []
    tid = {"5": 1, "6": 1, "7": 1}

    def new_id(cam):
        tid[cam] += 1
        return tid[cam] - 1

    # ---- camera 5: people
    t = 0.0
    while t < a.seconds - 10:
        kind = rnd.choice(["walk", "walk", "walk", "stay", "fall", "queue"])
        start = t + rnd.uniform(0, 2)
        if kind == "walk":
            x0, y0 = rnd.uniform(0.02, 0.98), rnd.uniform(0.05, 0.95)
            x1, y1 = rnd.uniform(0.02, 0.98), rnd.uniform(0.05, 0.95)
            dur = rnd.uniform(4, 15)
        elif kind == "stay":
            x0, y0 = rnd.uniform(0.1, 0.4), rnd.uniform(0.2, 0.8)
            x1, y1 = x0 + rnd.uniform(-0.05, 0.05), y0 + rnd.uniform(-0.05, 0.05)
            dur = rnd.uniform(10, 30)
        elif kind == "queue":
            x0, y0 = rnd.uniform(0.6, 0.9), rnd.uniform(0.55, 0.9)
            x1, y1 = x0 + 0.02, y0
            dur = rnd.uniform(8, 25)
        else:
            x0, y0 = rnd.uniform(0.2, 0.8), rnd.uniform(0.3, 0.7)
            x1, y1 = x0 + 0.01, y0
            dur = rnd.uniform(8, 14)
        tracks.append(dict(cam="5", cls="person", track=new_id("5"), start=start, dur=dur, kind=kind,
                           p0=(x0, y0), p1=(x1, y1), switch=rnd.random() < 0.15 and dur > 6,
                           dip=rnd.random() < 0.2))
        t += rnd.uniform(0.6, 2.5) / a.scale
    # fire bursts
    fires = [(rnd.uniform(10, a.seconds - 20), rnd.uniform(2, 6)) for _ in range(4)]

    # ---- camera 6: vehicles
    t = 0.0
    while t < a.seconds - 15:
        kind = rnd.choice(["down", "down", "up", "park", "moto", "flip"])
        cls = "motorbike" if kind == "moto" else "car"  # vehicle_det: car (incl. buses / trucks) | motorbike
        start = t + rnd.uniform(0, 2)
        plate = rnd.choice(plates_known) if rnd.random() < 0.6 else plate_text(rnd)
        if kind == "park":
            x = rnd.uniform(0.86, 0.95)
            p0, p1, dur = (x, rnd.uniform(0.2, 0.8)), None, rnd.uniform(15, 60)
            p1 = (p0[0], p0[1] + 0.01)
        else:
            x = rnd.uniform(0.25, 0.75)
            p0, p1 = ((x, 0.05), (x + rnd.uniform(-0.05, 0.05), 0.97)) if kind != "up" else \
                ((x, 0.97), (x + rnd.uniform(-0.05, 0.05), 0.05))
            dur = rnd.uniform(2.5, 9)
        tracks.append(dict(cam="6", cls=cls, track=new_id("6"), start=start, dur=dur, kind=kind, p0=p0, p1=p1,
                           plate=plate, noise=rnd.choice([0.0, 0.2, 0.5]), conf=rnd.uniform(0.5, 0.95),
                           switch=kind in ("moto", "flip") or rnd.random() < 0.1, dip=rnd.random() < 0.1,
                           nocls=rnd.random() < 0.08))
        t += rnd.uniform(1.0, 3.5) / a.scale

    # ---- camera 7: door groups
    t = 0.0
    while t < a.seconds - 15:
        n = rnd.choice([1, 2, 2, 3])
        start = t
        for j in range(n):
            ident = rnd.choice([200, 201, 202, 203, None, None])
            tracks.append(dict(cam="7", cls="person", track=new_id("7"), start=start + 0.7 * j, dur=rnd.uniform(4, 7),
                               kind="door", p0=(rnd.uniform(0.3, 0.7), 0.15), p1=(rnd.uniform(0.3, 0.7), 0.9),
                               ident=ident, switch=False, dip=False))
        t += rnd.uniform(6, 14) / a.scale

    # expand ID switches / class flips: the second half of a track continues under a new id (gap of a few frames)
    expanded = []
    for tr in tracks:
        if not tr.get("switch"):
            expanded.append(dict(tr, seg=(0.0, 1.0)))
            continue
        cut = rnd.uniform(0.35, 0.65)
        gap = rnd.uniform(0.0, 0.08)
        a1 = dict(tr, seg=(0.0, cut))
        b1 = dict(tr, seg=(cut + gap, 1.0), track=new_id(tr["cam"]))
        expanded.append(a1)
        expanded.append(b1)
        if tr["kind"] == "flip" and rnd.random() < 0.5:  # a second class track on the same car for a moment (IoU link)
            expanded.append(dict(tr, seg=(cut - 0.1, cut + 0.05), cls="motorbike", size_cls="car",
                                 track=new_id(tr["cam"]), overlap=True))
    tracks = expanded

    out = open(os.path.join(a.out, "engine.jsonl"), "w", encoding="utf-8")
    n_lines = 0

    def emit(line):
        nonlocal n_lines
        out.write(line + "\n")
        n_lines += 1

    for c in ("5", "6", "7"):
        emit(json.dumps({"t": "camstate", "cam": c, "up": True, "restarts": 0}))
    last_attr: dict = {}
    # tracks by start of their visible segment (a sliding window of the active ones: long soak runs stay linear)
    by_cam = {c: sorted((tr for tr in tracks if tr["cam"] == c), key=lambda tr: tr["start"] + tr["seg"][0] * tr["dur"])
              for c in ("5", "6", "7")}
    ptr = {c: 0 for c in by_cam}
    active = {c: [] for c in by_cam}
    n_frames = int(a.seconds * 30)
    for k in range(n_frames):
        ts_s = k / 30.0
        for cam in ("5", "6", "7"):
            step = 30 // fps[cam]
            if k % step:
                continue
            ts = T0 + int(round(ts_s * 1000))
            objs, attrs = [], []
            lst = by_cam[cam]
            while ptr[cam] < len(lst) and lst[ptr[cam]]["start"] + lst[ptr[cam]]["seg"][0] * lst[ptr[cam]]["dur"] <= ts_s:
                active[cam].append(lst[ptr[cam]])
                ptr[cam] += 1
            active[cam] = [tr for tr in active[cam] if ts_s < tr["start"] + tr["seg"][1] * tr["dur"]]
            for tr in active[cam]:
                u = (ts_s - tr["start"]) / tr["dur"]
                if not (tr["seg"][0] <= u < tr["seg"][1]):
                    continue
                (x0, y0), (x1, y1) = tr["p0"], tr["p1"]
                x, y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
                if cam == "6":
                    w, h = (0.06, 0.09) if tr.get("size_cls", tr["cls"]) == "motorbike" else (0.16, 0.13)
                    if tr.get("overlap"):
                        w, h = w * 1.05, h * 1.05
                else:
                    w, h = 0.05, 0.2
                    if tr["kind"] == "fall" and u > 0.45:
                        w, h = 0.2, 0.07  # lying
                conf = tr.get("conf", 0.85)
                if tr.get("dip") and 0.4 < u < 0.55:
                    conf = 0.2
                held = rnd.random() < 0.03
                jx = 0.002 * math.sin(k * 0.7 + tr["track"])
                o = {"x": round(x - w / 2, 4), "y": round(y - h / 2, 4), "w": round(w, 4), "h": round(h, 4),
                     "cls": tr["cls"], "conf": round(conf, 3), "track": tr["track"], "held": held,
                     "cx": round(x + jx, 4), "cy": round(y, 4)}
                if not held:
                    o.update(rx=round(x - w / 2 + jx, 4), ry=round(y - h / 2, 4), rw=round(w, 4), rh=round(h, 4))
                objs.append(o)
                key = (cam, tr["track"])
                if cam == "6" and not held and "plate" in tr and ts_s - last_attr.get(key, -9) >= 0.2 and \
                        0.15 < u < 0.85 and rnd.random() < 0.8:
                    last_attr[key] = ts_s
                    text = noisy(tr["plate"], rnd, tr["noise"])
                    at = {"t": "attr", "cam": cam, "track": tr["track"], "kind": "plate", "text": text,
                          "conf": round(rnd.uniform(0.3, 1.0) * tr["conf"], 3), "ts": ts,
                          "area": rnd.choice([None, rnd.randint(200, 5000)]),
                          "box": {"x": round(x - 0.02, 4), "y": round(y + 0.02, 4), "w": 0.04, "h": 0.015}}
                    if at["area"] is None:
                        del at["area"]
                    if not tr.get("nocls"):
                        at["cls"] = tr["cls"]
                    attrs.append(at)
                    if tr["cls"] == "car" and rnd.random() < 0.2:
                        attrs.append({"t": "attr", "cam": cam, "track": tr["track"], "cls": tr["cls"],
                                      "kind": "vehicle_attr", "brand": rnd.choice(["Toyota", "Kia", "Ford"]),
                                      "color": rnd.choice(["white", "black", "red"]), "seat": "5_seat",
                                      "conf": round(rnd.uniform(0.3, 0.9), 3), "ts": ts})
                if cam == "7" and not held and ts_s - last_attr.get(key, -9) >= 0.25 and u > 0.1:
                    last_attr[key] = ts_s
                    vec = unit(rng) if tr["ident"] is None else base[tr["ident"]] + 0.15 * unit(rng)
                    attrs.append({"t": "attr", "cam": cam, "track": tr["track"], "cls": "person", "kind": "face_emb",
                                  "vec": [round(float(v), 6) for v in vec], "q": round(rnd.uniform(0.3, 1.0), 3),
                                  "ts": ts})
            if cam == "5":
                for (fs, fd) in fires:
                    # the fire detector is a frame-stage model now (up to 15 fps): boxes on most frames of a burst
                    if fs <= ts_s < fs + fd and rnd.random() < 0.7:
                        objs.append({"x": 0.7, "y": 0.2, "w": 0.1, "h": 0.1, "cls": rnd.choice(["fire", "smoke"]),
                                     "conf": 0.7, "track": 900 + int(fs), "held": False})
            emit(json.dumps({"t": "boxes", "cam": cam, "ts": ts, "w": 1920, "h": 1080, "objs": objs}))
            for x_ in attrs:
                emit(json.dumps(x_))
        if k % 300 == 0:
            emit(json.dumps({"t": "stat", "decoded_fps": 25.0, "per_cam": {}}))
    out.close()
    print(f"{len(tracks)} tracks, {n_lines} lines -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
