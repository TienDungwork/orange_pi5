#!/usr/bin/env python3
"""Fake aibox-engine speaking the ARCHITECTURE §5 JSON-lines protocol (no camera, no NPU).

    python -m aibox_runner --engine-cmd "python runner/tools/fake_engine.py"

Per camera it simulates people walking left<->right across the frame, a car that drives in and parks, and
(if the camera asks for fire/smoke classes) a fire blob every ~40 s. Emits boxes / camstate / models / stat,
face_emb attrs (if an embedding crop model is configured), plate attrs (if an ocr crop model is configured),
answers snap with a generated 1280x720 JPEG and embed with a deterministic vector.
Env: FAKE_FAIL_MODELS=id1,id2 (report as failed), AIBOX_SNAP_DIR (default /dev/shm/aibox or %TEMP%/aibox).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import tempfile
import threading
import time

LOCK = threading.Lock()
STATE = {"models": {}, "cams": {}, "quit": False}
FAIL = {m for m in os.environ.get("FAKE_FAIL_MODELS", "").split(",") if m}
SNAP_DIR = os.environ.get("AIBOX_SNAP_DIR") or ("/dev/shm/aibox" if os.path.isdir("/dev/shm") else
                                                os.path.join(tempfile.gettempdir(), "aibox"))
VEHICLES = {"car", "motorbike", "bus", "truck", "bicycle"}
T_START = time.time()


def emit(obj: dict) -> None:
    line = json.dumps(obj, separators=(",", ":"))
    with LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def unit_vec(seed: str, dim: int) -> list[float]:
    rnd = random.Random(seed)
    v = [rnd.gauss(0, 1) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [round(x / n, 5) for x in v]


def scene(cam_id: str, t: float, classes: set[str]) -> list[dict]:
    """Deterministic moving objects for time t (seconds)."""
    objs = []
    t -= T_START  # small track ids
    seed = int(hashlib.md5(cam_id.encode()).hexdigest()[:6], 16)
    if "person" in classes or not classes:
        for i in range(3):
            period = 16.0 + 4 * i
            phase = (t + seed % 7 + i * 5.0) / period
            cycle = int(phase)
            u = phase - cycle
            x = -0.1 + 1.2 * u if (cycle + i) % 2 == 0 else 1.1 - 1.2 * u
            y = 0.35 + 0.15 * i + 0.03 * math.sin(t + i)
            if -0.08 < x < 1.0:
                objs.append({"x": round(max(0.0, x), 4), "y": round(y, 4), "w": 0.06, "h": 0.22, "cls": "person",
                             "conf": round(0.55 + 0.4 * abs(math.sin(t * 0.7 + i)), 3),
                             "track": 1 + i + 3 * cycle, "held": random.random() < 0.03})
    if classes & VEHICLES:
        cls = "car" if "car" in classes else sorted(classes & VEHICLES)[0]
        cycle = int(t // 90)
        u = (t % 90) / 90
        x = 0.05 + min(u, 0.25) * 2.4  # drives in for ~22 s, then parks at x=0.65
        objs.append({"x": round(min(x, 0.65), 4), "y": 0.62, "w": 0.18, "h": 0.14, "cls": cls, "conf": 0.88,
                     "track": 100 + cycle, "held": False})
    if classes & {"fire", "smoke"} and (t % 40) < 10:
        objs.append({"x": 0.12, "y": 0.1, "w": 0.1, "h": 0.12, "cls": "fire" if "fire" in classes else "smoke",
                     "conf": 0.7, "track": 500 + int(t // 40), "held": False})
    return objs


def snapshot(cam_id: str, req: str) -> dict:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return {"t": "snap", "req": req, "ok": False, "error": "Pillow missing"}
    os.makedirs(SNAP_DIR, exist_ok=True)
    w, h = 1280, 720
    img = Image.new("RGB", (w, h), (40, 48, 60))
    d = ImageDraw.Draw(img)
    for gx in range(0, w, 80):
        d.line([(gx, 0), (gx, h)], fill=(52, 60, 74))
    d.text((20, 20), f"FAKE CAM {cam_id}  {time.strftime('%H:%M:%S')}", fill=(255, 255, 255))
    cam = STATE["cams"].get(cam_id) or {}
    for o in scene(cam_id, time.time(), cam.get("_classes", set())):
        x0, y0 = o["x"] * w, o["y"] * h
        d.rectangle([x0, y0, x0 + o["w"] * w, y0 + o["h"] * h], fill=(180, 160, 120))
    path = os.path.join(SNAP_DIR, f"{req}.jpg")
    img.save(path, "JPEG", quality=80)
    return {"t": "snap", "req": req, "path": path, "ok": True}


def handle(cmd: dict) -> None:
    c = cmd.get("cmd")
    if c == "model":
        STATE["models"][cmd["id"]] = cmd
        loaded = [m for m in STATE["models"] if m not in FAIL]
        emit({"t": "models", "loaded": loaded, "failed": {m: "file not found" for m in STATE["models"] if m in FAIL}})
    elif c == "camera":
        classes = set()
        for v in (cmd.get("classes") or {}).values():
            classes |= set(v)
        new = cmd["id"] not in STATE["cams"]
        STATE["cams"][cmd["id"]] = dict(cmd, _classes=classes, _next=0.0, _attr=0.0)
        if new:
            emit({"t": "camstate", "cam": cmd["id"], "up": True, "restarts": 0})
    elif c == "del":
        STATE["cams"].pop(cmd.get("id"), None)
    elif c == "snap":
        emit(snapshot(str(cmd.get("id")), str(cmd.get("req"))))
    elif c == "embed":
        model = STATE["models"].get(cmd.get("model")) or {}
        dim = int(((model.get("output") or {}).get("dim")) or 128)
        try:
            data = open(cmd["path"], "rb").read()
            emit({"t": "embed", "req": cmd["req"], "ok": True, "vec": unit_vec(hashlib.md5(data).hexdigest(), dim)})
        except OSError as exc:
            emit({"t": "embed", "req": cmd.get("req"), "ok": False, "error": str(exc)})
    elif c == "quit":
        STATE["quit"] = True


def reader() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            handle(json.loads(line))
        except Exception as exc:  # noqa: BLE001
            emit({"t": "log", "level": "warn", "msg": f"bad command: {exc}"})
    STATE["quit"] = True


def main() -> int:
    threading.Thread(target=reader, daemon=True).start()
    emit({"t": "log", "level": "info", "msg": "fake engine ready"})
    last_stat = time.time()
    frames = 0
    while not STATE["quit"]:
        now = time.time()
        for cid, cam in list(STATE["cams"].items()):
            fps = float(cam.get("fps") or 10)
            if now < cam["_next"]:
                continue
            cam["_next"] = now + 1.0 / max(fps, 0.5)
            objs = scene(cid, now, cam["_classes"])
            emit({"t": "boxes", "cam": cid, "ts": int(now * 1000), "w": int(cam.get("width") or 1920),
                  "h": int(cam.get("height") or 1080), "objs": objs})
            frames += 1
            if now - cam["_attr"] >= 1.0:
                cam["_attr"] = now
                crops = [STATE["models"].get(m) or {} for m in cam.get("crop_models") or []]
                for o in objs:
                    if o["held"]:
                        continue
                    if o["cls"] == "person" and any(m.get("type") == "embedding" for m in crops):
                        dim = next(int((m.get("output") or {}).get("dim") or 128) for m in crops if m.get("type") == "embedding")
                        emit({"t": "attr", "cam": cid, "track": o["track"], "cls": "person", "kind": "face_emb",
                              "vec": unit_vec(f"{cid}-{o['track']}", dim), "q": 0.9})
                    if o["cls"] in VEHICLES and any(m.get("type") == "ocr_ctc" for m in crops):
                        plate = ["30A12345", "29X112345", "51G99999"][o["track"] % 3]
                        emit({"t": "attr", "cam": cid, "track": o["track"], "cls": o["cls"], "kind": "plate",
                              "text": plate, "conf": 0.93})
        if now - last_stat >= 10:
            dt = now - last_stat
            emit({"t": "stat", "decoded_fps": round(frames / dt, 1), "processed_fps": round(frames / dt, 1),
                  "npu_busy": 0.1, "frames_per_call": 1.0, "e2e_p50_ms": 30, "e2e_p95_ms": 45, "cpu": 0.05,
                  "mem_avail_mb": 4000,
                  "per_cam": {cid: {"proc": float(c.get("fps") or 10), "dec": float(c.get("fps") or 10)}
                              for cid, c in STATE["cams"].items()}})
            last_stat, frames = now, 0
        time.sleep(0.01)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
