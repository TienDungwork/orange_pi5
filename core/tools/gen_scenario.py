#!/usr/bin/env python3
"""Synthesise a face scenario for the replay comparison: <out>/config.json (runtime config) + <out>/engine.jsonl
(engine stdout: boxes / attr / camstate / stat lines). Deterministic (seeded).

Camera 3 (person boxes, coco6): face_recognition alert_on all + face_attendance (polygon) — staff, VIP, blacklist,
strangers, noisy / low-quality votes, box-score dips, held boxes, a track lost and GC'd.
Camera 4 (head boxes): unauthorized_person (zone, allowed department) + face_recognition — v0.10.2 head voting.

    python core/tools/gen_scenario.py OUT_DIR [--seconds 120]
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


def unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=DIM)
    return v / np.linalg.norm(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--per-step", type=int, default=1, help="new tracks per camera per step (soak: more churn)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    rnd = random.Random(7)
    emps = []
    cats = ["staff", "staff", "staff", "vip", "blacklist", "staff"]
    depts = ["Kho", "Kế toán", "Kho", None, None, "IT"]
    base = {}
    for i in range(6):
        v = unit(rng)
        base[100 + i] = v
        e2 = v + 0.15 * unit(rng)
        emps.append({"id": 100 + i, "name": f"Nhân viên {i}", "code": f"NV{i:02d}", "department": depts[i],
                     "category": cats[i], "embeddings": [v.round(6).tolist(), (e2 / np.linalg.norm(e2)).round(6).tolist()]})
    zone = [{"x": 0.1, "y": 0.1}, {"x": 0.9, "y": 0.1}, {"x": 0.9, "y": 0.9}, {"x": 0.1, "y": 0.9}]
    models = [
        {"id": "coco6_det", "type": "yolo_det", "stage": "frame", "classes": ["person", "car"],
         "provides": ["detect:person", "detect:car"], "files": {"8": "coco6.cix"}, "cost_ms": 3.0},
        {"id": "head_det", "type": "yolo_det", "stage": "frame", "classes": ["head", "head"],
         "class_quality": ["good", "bad"], "provides": ["detect:head"], "files": {"8": "head.cix"}},
        {"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"],
         "provides": ["face:detect"], "files": {"1": "f.cix"}},
        {"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "output": {"dim": DIM},
         "provides": ["face:embed"], "files": {"1": "e.cix"}},
    ]
    cfg = {
        "version": 11,
        "cameras": [
            {"id": 3, "code": "c3", "name": "Cổng", "rtsp_url": "rtsp://127.0.0.1:8554/restream/c3", "is_active": True,
             "codec": "h264", "width": 1920, "height": 1080},
            {"id": 4, "code": "c4", "name": "Kho", "rtsp_url": "rtsp://127.0.0.1:8554/restream/c4", "is_active": True,
             "codec": "hevc", "width": 2560, "height": 1440, "fps": 25},
        ],
        "rules": [
            {"id": 31, "camera_id": 3, "type": "face_recognition", "is_enabled": True, "event_type": "face",
             "config": {"alert_on": "all", "similarity": 0.55, "notify": True, "cooldown_s": 5}},
            {"id": 32, "camera_id": 3, "type": "face_attendance", "is_enabled": True, "event_type": "attendance",
             "config": {"similarity": 0.55, "mode": "both", "polygon": zone, "sighting_cooldown_min": 0.5}},
            {"id": 41, "camera_id": 4, "type": "unauthorized_person", "is_enabled": True, "event_type": "unauthorized",
             "config": {"similarity": 0.55, "polygon": zone, "allowed_departments": ["kho"], "unknown_timeout_s": 4}},
            {"id": 42, "camera_id": 4, "type": "face_recognition", "is_enabled": True,
             "config": {"alert_on": "stranger", "similarity": 0.55}},
        ],
        "models": models,
        "employees": emps,
        "plates": [],
        "settings": {"events": {"image": "overview"}},
    }
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)

    # tracks: (cam, cls, track, start_s, dur_s, identity: emp id | None (stranger), noise, quality range)
    tracks = []
    tid = {"3": 1, "4": 1}
    t = 0.0
    while t < a.seconds - 5:
        for cam, cls in [("3", "person"), ("4", "head")] * a.per_step:
            ident = rnd.choice([100, 101, 102, 103, 104, 105, None, None])
            tracks.append(dict(cam=cam, cls=cls, track=tid[cam], start=t + rnd.uniform(0, 3), dur=rnd.uniform(3, 14),
                               ident=ident, noise=rnd.choice([0.05, 0.2, 0.45]), y=rnd.uniform(0.3, 0.7),
                               lowq=rnd.random() < 0.3, dip=rnd.random() < 0.25))
            tid[cam] += 1
        t += rnd.uniform(1.5, 4.0)
    lines = [json.dumps({"t": "camstate", "cam": c, "up": True, "restarts": 0}) for c in ("3", "4")]
    fps = {"3": 10, "4": 15}
    last_attr: dict[tuple, float] = {}
    n_frames = int(a.seconds * 30)
    for k in range(n_frames):
        ts_s = k / 30.0
        for cam in ("3", "4"):
            step = 30 // fps[cam]
            if k % step:
                continue
            ts = T0 + int(round(ts_s * 1000))
            objs = []
            attrs = []
            for tr in tracks:
                if tr["cam"] != cam or not (tr["start"] <= ts_s < tr["start"] + tr["dur"]):
                    continue
                u = (ts_s - tr["start"]) / tr["dur"]
                x = 0.05 + 0.9 * u
                w, h = (0.06, 0.25) if tr["cls"] == "person" else (0.04, 0.06)
                conf = 0.85 if not (tr["dip"] and 0.4 < u < 0.6) else 0.15
                held = rnd.random() < 0.03
                o = {"x": round(x - w / 2, 4), "y": round(tr["y"] - h / 2, 4), "w": w, "h": h, "cls": tr["cls"],
                     "conf": conf, "track": tr["track"], "held": held,
                     "cx": round(x + 0.003 * math.sin(k), 4), "cy": round(tr["y"], 4)}
                if not held:
                    o.update(rx=round(x - w / 2 + 0.002, 4), ry=round(tr["y"] - h / 2, 4), rw=w, rh=h)
                objs.append(o)
                # face votes: person tracks ~4/s, head tracks 1/s (the engine's best face per second)
                period = 0.25 if tr["cls"] == "person" else 1.0
                key = (cam, tr["track"])
                if not held and ts_s - last_attr.get(key, -9) >= period and u > 0.1:
                    last_attr[key] = ts_s
                    if tr["ident"] is None:
                        v = unit(rng)
                    else:
                        v = base[tr["ident"]] + tr["noise"] * unit(rng)
                    q = rnd.uniform(0.0, 0.3) if tr["lowq"] else rnd.uniform(0.3, 1.0)
                    attrs.append({"t": "attr", "cam": cam, "track": tr["track"], "cls": tr["cls"], "kind": "face_emb",
                                  "vec": [round(float(x_), 6) for x_ in v], "q": round(q, 3), "ts": ts})
            lines.append(json.dumps({"t": "boxes", "cam": cam, "ts": ts, "w": 1920, "h": 1080, "objs": objs}))
            lines.extend(json.dumps(x_) for x_ in attrs)
        if k % 300 == 0:
            lines.append(json.dumps({"t": "stat", "decoded_fps": 25.0, "per_cam": {"3": {"proc": 10, "dec": 25},
                                                                                     "4": {"proc": 15, "dec": 25}}}))
    with open(os.path.join(a.out, "engine.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(tracks)} tracks, {len(lines)} lines -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
