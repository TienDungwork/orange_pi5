#!/usr/bin/env python3
"""End-to-end protocol test of aibox-engine (fake-NPU build) on x86/WSL.

Drives the binary over stdin/stdout (JSON lines, docs/ARCHITECTURE.md §5) with local test videos (generated with
ffmpeg testsrc) and asserts the shape of every stdout message plus the main behaviours:
models loaded/failed, camstate up/down, boxes per processed frame at the camera fps, class filter, held tracks,
lowfps model rate, per-model rates on one stream (model_fps, skipped models carried as held tracks), crop chain (face_det -> face_emb attrs, face_det-only camera, per-camera crop_interval_s, crop
queue overflow), embed (JPEG/PNG/black/undecodable, int16/int8 models), snapshots (JPEG 1280x720), stat, config
update without restart, del, bad input, quit.

    python3 engine/tests/protocol_test.py [--bin engine/build-fake/aibox-engine] [--keep]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED_T = {"boxes", "attr", "snap", "camstate", "models", "stat", "log", "embed"}
FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  ok   {msg}")
    else:
        print(f"  FAIL {msg}")
        FAILURES.append(msg)


# ------------------------------------------------------------------ message shape validation
def num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate(m: dict) -> str | None:
    t = m.get("t")
    if t not in ALLOWED_T:
        return f"unknown t {t!r}"
    if t == "boxes":
        if not (isinstance(m.get("cam"), str) and isinstance(m.get("ts"), int) and isinstance(m.get("w"), int)
                and isinstance(m.get("h"), int) and isinstance(m.get("objs"), list)):
            return "boxes header"
        for o in m["objs"]:
            # cx/cy: centre of the tracker's unsmoothed box (what rules test against lines and zones)
            # rx..rh: this frame's detection box (live tracks only); good: head quality (class_quality models)
            base = {"x", "y", "w", "h", "cx", "cy", "cls", "conf", "track", "held"}
            if not (base <= set(o) <= base | {"rx", "ry", "rw", "rh", "good"}):
                return f"obj keys {sorted(o)}"
            if o["held"] and "rx" in o:
                return "held box with a detection box"
            if not all(num(o[k]) for k in ("x", "y", "w", "h", "conf")):
                return "obj numbers"
            if not (0 <= o["x"] <= 1 and 0 <= o["y"] <= 1 and 0 < o["w"] <= 1 and 0 < o["h"] <= 1
                    and o["x"] + o["w"] <= 1.0001 and o["y"] + o["h"] <= 1.0001):
                return f"obj out of range {o}"
            if not (isinstance(o["cls"], str) and isinstance(o["track"], int) and isinstance(o["held"], bool)):
                return "obj types"
    elif t == "camstate":
        if not (isinstance(m.get("cam"), str) and isinstance(m.get("up"), bool) and isinstance(m.get("restarts"), int)):
            return "camstate"
    elif t == "models":
        if not (isinstance(m.get("loaded"), list) and isinstance(m.get("failed"), dict)):
            return "models"
    elif t == "snap":
        if not (isinstance(m.get("req"), str) and isinstance(m.get("path"), str) and isinstance(m.get("ok"), bool)):
            return "snap"
    elif t == "stat":
        for k in ("decoded_fps", "processed_fps", "npu_busy", "frames_per_call", "e2e_p50_ms", "e2e_p95_ms", "cpu",
                  "mem_avail_mb"):
            if not num(m.get(k)):
                return f"stat {k}"
        if not isinstance(m.get("per_cam"), dict):
            return "stat per_cam"
        for v in m["per_cam"].values():
            if not (num(v.get("proc")) and num(v.get("dec"))):
                return "stat per_cam entry"
    elif t == "log":
        if m.get("level") not in ("info", "warn", "error") or not isinstance(m.get("msg"), str):
            return "log"
    elif t == "attr":
        if not (isinstance(m.get("cam"), str) and isinstance(m.get("track"), int) and isinstance(m.get("cls"), str)
                and isinstance(m.get("kind"), str)):
            return "attr"
    elif t == "embed":
        if not (isinstance(m.get("req"), str) and isinstance(m.get("ok"), bool)):
            return "embed"
        if m["ok"] and not (isinstance(m.get("vec"), list) and all(num(v) for v in m["vec"])):
            return "embed vec"
        if not m["ok"] and not isinstance(m.get("error"), str):
            return "embed error"
    return None


class Engine:
    def __init__(self, cmd: list[str]):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.msgs: list[tuple[float, dict]] = []
        self.bad: list[str] = []
        self.lock = threading.Lock()
        self.stderr: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read(self) -> None:
        for line in self.p.stdout:
            line = line.rstrip("\n")
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                self.bad.append(f"not json: {line[:200]}")
                continue
            err = validate(m) if isinstance(m, dict) else "not an object"
            if err:
                self.bad.append(f"{err}: {line[:300]}")
            with self.lock:
                self.msgs.append((time.monotonic(), m))

    def _read_err(self) -> None:
        for line in self.p.stderr:
            self.stderr.append(line.rstrip("\n"))

    def send(self, obj) -> None:
        line = obj if isinstance(obj, str) else json.dumps(obj)
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def select(self, t: str | None = None, since: float = 0.0, **kv) -> list[dict]:
        with self.lock:
            out = []
            for ts, m in self.msgs:
                if ts < since or (t and m.get("t") != t):
                    continue
                if all(m.get(k) == v for k, v in kv.items()):
                    out.append(m)
            return out

    def wait(self, pred, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.05)
        return pred()


def make_video(path: Path, codec: str, size: str, fps: int) -> None:
    if path.exists():
        return
    enc = ["-c:v", "libx264", "-g", str(fps)] if codec == "h264" else ["-c:v", "libx265", "-x265-params",
                                                                          f"keyint={fps}:log-level=error"]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}",
                    "-t", "6", "-pix_fmt", "yuv420p", *enc, str(path)], check=True)


def jpeg_size(path: Path) -> tuple[int, int] | None:
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        seglen = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + seglen
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(HERE.parent / "build-fake" / "aibox-engine"))
    ap.add_argument("--keep", action="store_true", help="keep the temp dir")
    ap.add_argument("--rtsp", help="also test a live RTSP H.264 source, e.g. rtsp://127.0.0.1:58554/restream/c1")
    ap.add_argument("--stderr-out", help="write the engine's stderr to this file (e.g. sanitizer reports)")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="aibox-test-"))
    vids = Path(tempfile.gettempdir()) / "aibox-test-videos"
    vids.mkdir(exist_ok=True)
    h264, hevc = vids / "h264_720p25.mp4", vids / "hevc_1080p25.mp4"
    make_video(h264, "h264", "1280x720", 25)
    make_video(hevc, "hevc", "1920x1080", 25)
    models = tmp / "models"
    models.mkdir()
    for n in ("p_b2.cix", "p_b4.cix", "p_b8.cix", "coco_b4.cix", "face_b1.cix", "face_b8.cix", "arc_b8_int16.cix",
              "arc_b1_int8.cix", "arc_b8_int8.cix", "fire_b4.cix", "cls.cix"):
        (models / n).write_bytes(b"fake")
    snapdir = tmp / "snap"

    eng = Engine([args.bin, "--sw-decode", "--stat-interval", "2", "--startup-grace", "8",
                  "--snap-dir", str(snapdir)])
    t0 = time.monotonic()
    try:
        print("startup")
        check(eng.wait(lambda: eng.select("models"), 5), "initial models message")
        check(eng.wait(lambda: any("ready" in m["msg"] for m in eng.select("log")), 5), "ready log")

        eng.send({"cmd": "embed", "req": "e0", "path": "/nonexistent.jpg"})
        check(eng.wait(lambda: eng.select("embed", req="e0"), 3), "embed answered before any model")
        e0 = eng.select("embed", req="e0")
        check(bool(e0) and e0[0]["ok"] is False and e0[0]["error"] == "no embedding model", f"embed w/o model {e0}")

        print("models")
        since = time.monotonic()
        eng.send({"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame",
                  "files": {"2": str(models / "p_b2.cix"), "4": str(models / "p_b4.cix"), "8": str(models / "p_b8.cix")},
                  "input": {"width": 640, "height": 384}, "classes": ["person"],
                  "output": {"format": "yolo11_normboxes_int8"}})
        eng.send({"cmd": "model", "id": "coco_det", "type": "yolo_det", "stage": "frame",
                  "files": {"4": str(models / "coco_b4.cix")}, "input": {"width": 640, "height": 640},
                  "classes": ["person", "car", "bicycle"], "output": {"format": "yolo11_normboxes_int8"}})
        eng.send({"cmd": "model", "id": "vehicle_det", "type": "yolo_det", "stage": "frame",
                  "files": {"8": str(models / "missing.cix")}, "classes": ["car"]})
        eng.send({"cmd": "model", "id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person"],
                  "files": {"1": str(models / "face_b1.cix"), "8": str(models / "face_b8.cix")},
                  "input": {"width": 320, "height": 320, "layout": "NHWC"}, "output": {"format": "yolov8_face_p1"}})
        eng.send({"cmd": "model", "id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det",
                  "files": {"8": str(models / "arc_b8_int16.cix")}, "output": {"dim": 512}})
        eng.send({"cmd": "model", "id": "fire_smoke", "type": "yolo_det", "stage": "lowfps", "fps": 2,
                  "files": {"4": str(models / "fire_b4.cix")}, "classes": ["fire", "smoke"]})
        eng.send({"cmd": "model", "id": "scene_cls", "type": "classify", "stage": "lowfps", "fps": 1,
                  "files": {"1": str(models / "cls.cix")}})
        eng.send({"cmd": "model", "id": "weird", "type": "transformer", "files": {"1": str(models / "cls.cix")}})
        eng.send({"cmd": "model", "id": "face_emb8", "type": "embedding", "stage": "crop", "after": "face_det",
                  "files": {"1": str(models / "arc_b1_int8.cix"), "8": str(models / "arc_b8_int8.cix")},
                  "input": {"width": 112, "height": 112, "layout": "NCHW", "mean": 127.5, "std": 127.5}})
        eng.send({"cmd": "model", "id": "face_bad", "type": "face_det", "stage": "crop", "crop_of": ["person"],
                  "files": {"1": str(models / "face_b1.cix")}, "output": {"format": "scrfd"}})
        ok = eng.wait(lambda: len(eng.select("models", since)) >= 10, 10)
        check(ok, "one models message per model command")
        last = eng.select("models", since)[-1]
        check(set(last["loaded"]) == {"person_det", "coco_det", "face_det", "face_emb", "face_emb8", "fire_smoke",
                                      "scene_cls"}, f"loaded = {sorted(last['loaded'])}")
        check("unsupported output format" in last["failed"].get("face_bad", ""),
              f"face_det with an unknown output format fails: {last['failed'].get('face_bad')}")
        check("vehicle_det" in last["failed"] and "not found" in last["failed"]["vehicle_det"],
              f"vehicle_det failed: {last['failed'].get('vehicle_det')}")
        check("weird" in last["failed"], "unknown type reported as failed")
        n_models = len(eng.select("models"))
        eng.send({"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame",
                  "files": {"2": str(models / "p_b2.cix"), "4": str(models / "p_b4.cix"), "8": str(models / "p_b8.cix")},
                  "input": {"width": 640, "height": 384}, "classes": ["person"],
                  "output": {"format": "yolo11_normboxes_int8"}})
        check(eng.wait(lambda: len(eng.select("models")) > n_models, 3), "re-declared unchanged model answers models")

        print("embed")
        photo, black, png, bad = tmp / "face.jpg", tmp / "black.jpg", tmp / "face.png", tmp / "bad.jpg"
        for path, src in ((photo, "testsrc=size=480x640"), (black, "color=c=black:size=480x640"),
                          (png, "testsrc=size=480x640")):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src, "-frames:v", "1",
                            str(path)], check=True)
        bad.write_bytes(bytes([0xFF, 0xD8, 0xFF, 0xD9]))
        eng.send({"cmd": "embed", "req": "e1", "path": str(photo), "model": "face_emb"})
        eng.send({"cmd": "embed", "req": "e2", "path": str(photo), "model": "nope"})
        eng.send({"cmd": "embed", "req": "e3", "path": str(photo), "model": "person_det"})
        eng.send({"cmd": "embed", "req": "e4", "path": str(tmp / "missing.jpg"), "model": "face_emb"})
        eng.send({"cmd": "embed", "req": "e5", "path": str(photo)})
        eng.send({"cmd": "embed", "req": "e6", "path": str(black), "model": "face_emb"})
        eng.send({"cmd": "embed", "req": "e7", "path": str(png), "model": "face_emb"})
        eng.send({"cmd": "embed", "req": "e8", "path": str(bad), "model": "face_emb"})
        eng.send({"cmd": "embed", "req": "e9", "path": str(photo), "model": "face_emb8"})
        eng.send({"cmd": "embed", "req": "e10", "path": str(photo), "model": "face_emb"})
        check(eng.wait(lambda: len(eng.select("embed")) >= 11, 8), "embed replies")
        res = {m["req"]: m for m in eng.select("embed")}
        err = {k: m.get("error") for k, m in res.items()}
        check(err.get("e2") == "unknown model", f"unknown model ({err.get('e2')})")
        check(err.get("e3") == "not an embedding model", f"wrong model type ({err.get('e3')})")
        check(str(err.get("e4")).startswith("file not found"), f"missing image ({err.get('e4')})")
        check(err.get("e6") == "no_face", f"black picture -> no_face ({err.get('e6')})")
        check(err.get("e8") not in (None, "no_face"), f"undecodable image -> error ({err.get('e8')})")

        def unit(v) -> bool:
            return isinstance(v, list) and len(v) == 512 and abs(sum(x * x for x in v) - 1) < 0.01

        def cos(a, b) -> float:
            return sum(x * y for x, y in zip(a, b))

        e1, e5, e7, e9, e10 = (res.get(k, {}) for k in ("e1", "e5", "e7", "e9", "e10"))
        check(e1.get("ok") is True and unit(e1.get("vec")), f"photo -> unit 512-d vector ({err.get('e1')})")
        check(e1.get("model") == "face_emb" and 0 <= e1.get("q", -1) <= 1 and 0.5 <= e1.get("conf", 0) <= 1
              and 0 < e1.get("box", {}).get("w", 0) < 1, f"embed reply model/q/conf/box {({k: v for k, v in e1.items() if k != 'vec'})}")
        check(e5.get("ok") is True and e5.get("model") == "face_emb", "no model -> first embedding model")
        check(e7.get("ok") is True and unit(e7.get("vec")), f"PNG decoded (ffmpeg) ({err.get('e7')})")
        check(e10.get("vec") == e1.get("vec"), "same photo -> same vector")
        if e1.get("ok") and e7.get("ok"):
            check(cos(e1["vec"], e7["vec"]) > 0.9, f"JPEG vs PNG of the same picture cos {cos(e1['vec'], e7['vec']):.3f}")
        check(e9.get("ok") is True and unit(e9.get("vec")), f"int8 embedding model ({err.get('e9')})")
        if e1.get("ok") and e9.get("ok"):
            check(cos(e1["vec"], e9["vec"]) > 0.9, f"int16 vs int8 input quantisation cos {cos(e1['vec'], e9['vec']):.3f}")

        print("cameras without codec/size (engine ffprobe)")
        since = time.monotonic()
        eng.send({"cmd": "camera", "id": "5", "url": str(h264), "fps": 5, "models": ["person_det"]})
        eng.send({"cmd": "camera", "id": "6", "url": str(hevc), "width": 1920, "height": 1080, "fps": 5,
                  "models": ["person_det"]})
        eng.send({"cmd": "camera", "id": "7", "url": "rtsp://127.0.0.1:9/nothing", "fps": 5, "models": ["person_det"]})
        check(eng.wait(lambda: eng.select("camstate", since, cam="5", up=True), 15), "cam 5 (no codec/size) up")
        check(eng.wait(lambda: eng.select("camstate", since, cam="6", up=True), 15), "cam 6 (no codec, hevc) up")
        check(eng.wait(lambda: eng.select("camstate", since, cam="7", up=False), 15), "cam 7 (probe fails) down")
        check(eng.wait(lambda: eng.select("boxes", since, cam="5") and eng.select("boxes", since, cam="6"), 5),
              "boxes for probed cameras")
        b5, b6 = eng.select("boxes", since, cam="5"), eng.select("boxes", since, cam="6")
        check(bool(b5) and (b5[0]["w"], b5[0]["h"]) == (1280, 720), "cam 5 w/h from probe = 1280x720")
        check(bool(b6) and (b6[0]["w"], b6[0]["h"]) == (1920, 1080), "cam 6 w/h = 1920x1080")
        check(any("probed" in m["msg"] for m in eng.select("log", since)), "probe logged")
        for cid in ("5", "6", "7"):
            eng.send({"cmd": "del", "id": cid})
        check(eng.wait(lambda: len(eng.select("camstate", since, up=False)) >= 4, 5), "probed cameras deleted")

        print("cameras")
        since = t_cams = time.monotonic()
        eng.send({"cmd": "camera", "id": "1", "url": str(h264), "codec": "h264", "width": 1280, "height": 720,
                  "fps": 10, "models": ["person_det"], "crop_models": ["face_det", "face_emb"],
                  "lowfps_models": ["fire_smoke", "scene_cls"], "classes": {"person_det": ["person"]}, "conf": 0.25})
        eng.send({"cmd": "camera", "id": "2", "url": "file://" + str(hevc), "codec": "h265", "width": 1920,
                  "height": 1080, "fps": 5, "models": ["coco_det", "vehicle_det"], "crop_models": [],
                  "lowfps_models": [], "classes": {"coco_det": ["person", "car"]}, "conf": 0.3})
        eng.send({"cmd": "camera", "id": "3", "url": "rtsp://127.0.0.1:9/nothing", "codec": "h264", "width": 1920,
                  "height": 1080, "fps": 10, "models": ["person_det"]})
        # face detector only (no embedding model) and a per-camera crop interval
        eng.send({"cmd": "camera", "id": "8", "url": str(h264), "codec": "h264", "width": 1280, "height": 720,
                  "fps": 10, "models": ["person_det"], "crop_models": ["face_det"], "crop_interval_s": 1.0})
        check(eng.wait(lambda: eng.select("camstate", cam="1", up=True), 15), "camstate up cam 1")
        check(eng.wait(lambda: eng.select("camstate", cam="8", up=True), 15), "camstate up cam 8")
        check(eng.wait(lambda: eng.select("camstate", cam="2", up=True), 15), "camstate up cam 2")
        check(eng.wait(lambda: eng.select("camstate", cam="3", up=False), 15), "camstate down for unreachable cam 3")

        print("boxes (measuring 6 s)")
        time.sleep(2)
        m0 = time.monotonic()
        time.sleep(6)
        b1 = eng.select("boxes", m0, cam="1")
        b2 = eng.select("boxes", m0, cam="2")
        r1, r2 = len(b1) / 6, len(b2) / 6
        check(8 <= r1 <= 11, f"cam 1 boxes rate {r1:.1f}/s (fps 10)")
        check(4 <= r2 <= 5.6, f"cam 2 boxes rate {r2:.1f}/s (fps 5)")
        check(all(b["w"] == 1280 and b["h"] == 720 for b in b1), "cam 1 w/h = source size")
        check(all(b["w"] == 1920 and b["h"] == 1080 for b in b2), "cam 2 w/h = source size")
        check(all(x["ts"] < y["ts"] for x, y in zip(b1, b1[1:])), "cam 1 ts strictly increasing (frame order)")
        cls1 = {o["cls"] for b in eng.select("boxes", cam="1") for o in b["objs"]}
        cls2 = {o["cls"] for b in eng.select("boxes", cam="2") for o in b["objs"]}
        check({"person", "fire", "smoke"} <= cls1, f"cam 1 classes {sorted(cls1)}")
        check(cls2 == {"person", "car"}, f"cam 2 classes {sorted(cls2)} (bicycle filtered)")
        person_frames = [b for b in b1 if any(o["cls"] == "person" for o in b["objs"])]
        check(len(person_frames) >= 0.9 * len(b1), "person boxes on (almost) every cam 1 frame")
        # lowfps: detections on ~2 frames/s; on the frames in between its tracks are carried as held boxes
        fire_frames = [b for b in b1 if any(o["cls"] in ("fire", "smoke") and not o["held"] for o in b["objs"])]
        check(0 < len(fire_frames) <= 2.6 * 6, f"lowfps fire/smoke detected on {len(fire_frames)} frames in 6 s (fps 2)")
        ids = defaultdict(set)
        for b in eng.select("boxes", cam="1"):
            for o in b["objs"]:
                ids[o["cls"]].add(o["track"])
        # 3 fake objects -> 3 person tracks (lowfps classes may re-id: fake motion is fast for 2 fps)
        check(len(ids["person"]) == 3, f"stable person track ids {dict((k, sorted(v)) for k, v in ids.items())}")
        held = [o for b in eng.select("boxes") for o in b["objs"] if o["held"]]
        check(eng.wait(lambda: any(o["held"] for b in eng.select("boxes") for o in b["objs"]), 6),
              f"held (Kalman-predicted) boxes appear ({len(held)} so far)")
        empty = eng.select("boxes", cam="2")
        check(len(empty) > 0, "boxes emitted for cam 2")

        print("per-model rates on one stream (model_fps)")
        since = time.monotonic()
        # camera at 10 fps: person_det on every frame, coco_det (car) on every 2nd one; fire_smoke (lowfps) at 1 fps
        eng.send({"cmd": "camera", "id": "9", "url": str(h264), "codec": "h264", "width": 1280, "height": 720,
                  "fps": 10, "models": ["person_det", "coco_det"], "lowfps_models": ["fire_smoke"],
                  "classes": {"person_det": ["person"], "coco_det": ["car"]},
                  "model_fps": {"person_det": 10, "coco_det": 5, "fire_smoke": 1}, "conf": 0.25})
        check(eng.wait(lambda: eng.select("camstate", since, cam="9", up=True), 15), "camstate up cam 9")
        time.sleep(2)
        m9 = time.monotonic()
        time.sleep(6)
        b9 = eng.select("boxes", m9, cam="9")
        r9 = len(b9) / 6
        check(8 <= r9 <= 11, f"cam 9 boxes rate {r9:.1f}/s (camera fps 10 = fastest model)")
        car_live = [b for b in b9 if any(o["cls"] == "car" and not o["held"] for o in b["objs"])]
        car_any = [b for b in b9 if any(o["cls"] == "car" for o in b["objs"])]
        person_live = [b for b in b9 if any(o["cls"] == "person" and not o["held"] for o in b["objs"])]
        check(0.35 * len(b9) <= len(car_live) <= 0.65 * len(b9),
              f"coco_det at 5 of 10 fps: car detected on {len(car_live)}/{len(b9)} frames")
        check(len(car_any) >= 0.9 * len(b9), f"car tracks carried (held) on skipped frames: {len(car_any)}/{len(b9)}")
        check(len(person_live) >= 0.9 * len(b9), f"person_det on every frame: {len(person_live)}/{len(b9)}")
        fire9 = [b for b in b9 if any(o["cls"] in ("fire", "smoke") and not o["held"] for o in b["objs"])]
        check(3 <= len(fire9) <= 9, f"fire_smoke at model_fps 1 (not its manifest 2): {len(fire9)} frames in 6 s")
        carried = [o for b in b9 for o in b["objs"] if o["cls"] == "car" and o["held"]]
        check(bool(carried) and all("rx" not in o for o in carried), "carried tracks have no detection box")
        check(eng.wait(lambda: any("9" in (s.get("per_cam") or {}) and (s["per_cam"]["9"].get("models") or {}).get("coco_det")
                                   for s in eng.select("stat", m9)), 5), "stat per_cam models")
        st9 = [s["per_cam"]["9"].get("models") or {} for s in eng.select("stat", m9) if "9" in (s.get("per_cam") or {})]
        if st9:
            mr = st9[-1]
            check(3.5 <= mr.get("coco_det", 0) <= 6.5 and 8 <= mr.get("person_det", 0) <= 11,
                  f"stat model rates {mr}")
        eng.send({"cmd": "del", "id": "9"})

        print("crop chain (face_det -> face_emb)")
        a1 = eng.select("attr", m0, cam="1")
        a8 = eng.select("attr", m0, cam="8")
        emb1 = [a for a in a1 if a["kind"] == "face_emb"]
        n_tracks = len({o["track"] for b in b1 for o in b["objs"] if o["cls"] == "person"}) or 1
        check(len(emb1) >= 2 * 6 and not [a for a in a1 if a["kind"] != "face_emb"],
              f"cam 1: {len(emb1)} face_emb attrs in 6 s, nothing else ({ {a['kind'] for a in a1} })")
        check(len(emb1) <= (4 + 1) * n_tracks * 6, f"cam 1: <= 4/s per track (crop interval 0.25 s, {n_tracks} tracks)")
        person_ids = {o["track"] for b in eng.select("boxes", cam="1") for o in b["objs"] if o["cls"] == "person"}
        check({a["track"] for a in emb1} <= person_ids and all(a["cls"] == "person" for a in emb1),
              "face_emb tracks are cam 1 person tracks")
        good = [a for a in emb1 if len(a["vec"]) == 512 and abs(sum(x * x for x in a["vec"]) - 1) < 0.01
                and 0 <= a["q"] <= 1 and 0.5 <= a["conf"] <= 1 and isinstance(a["ts"], int)
                and a["model"] == "face_emb" and a["det_model"] == "face_det"
                and 0 <= a["box"]["x"] and a["box"]["x"] + a["box"]["w"] <= 1.0001 and 0 < a["box"]["w"] < 0.2
                and 0 <= a["box"]["y"] and a["box"]["y"] + a["box"]["h"] <= 1.0001]
        check(bool(emb1) and len(good) == len(emb1), f"face_emb fields ({len(good)}/{len(emb1)} valid): "
              f"{ {k: v for k, v in (emb1[0] if emb1 else {}).items() if k != 'vec'} }")
        ts1 = {b["ts"] for b in eng.select("boxes", cam="1")}
        check(all(a["ts"] in ts1 for a in emb1), "attr ts = ts of a boxes frame")
        det8 = [a for a in a8 if a["kind"] == "face_det"]
        n8 = len({o["track"] for b in eng.select("boxes", m0, cam="8") for o in b["objs"]}) or 1
        check(bool(det8) and len(det8) == len(a8) and all("vec" not in a for a in det8),
              f"cam 8 (face_det only): {len(det8)} face_det attrs, no vectors")
        check(len(det8) <= (1 + 1) * n8 * 6, f"cam 8 crop_interval_s 1 -> <= 1/s per track ({len(det8)}, {n8} tracks)")

        print("snap")
        since = time.monotonic()
        eng.send({"cmd": "snap", "id": "1", "req": "ev-123"})
        eng.send({"cmd": "snap", "id": "2", "req": "ev/../456"})
        eng.send({"cmd": "snap", "id": "99", "req": "ev-x"})
        check(eng.wait(lambda: len(eng.select("snap", since)) >= 3, 5), "3 snap replies")
        s1 = eng.select("snap", since, req="ev-123")
        check(bool(s1) and s1[0]["ok"] and s1[0]["path"] == str(snapdir / "ev-123.jpg"), f"snap cam 1 {s1}")
        if s1 and s1[0]["ok"]:
            check(jpeg_size(Path(s1[0]["path"])) == (1280, 720), "snap cam 1 is a 1280x720 JPEG")
        s2 = eng.select("snap", since, req="ev/../456")
        check(bool(s2) and s2[0]["ok"] and "/" not in Path(s2[0]["path"]).name and Path(s2[0]["path"]).parent == snapdir,
              f"snap req sanitised {s2}")
        if s2 and s2[0]["ok"]:
            check(jpeg_size(Path(s2[0]["path"])) == (1280, 720), "snap cam 2 (1080p source) is 1280x720")
        s3 = eng.select("snap", since, req="ev-x")
        check(bool(s3) and s3[0]["ok"] is False, "snap unknown camera -> ok false")

        print("stat")
        st = eng.select("stat")
        check(len(st) >= 3, f"{len(st)} stat messages (interval 2 s)")
        if st:
            s = st[-1]
            check({"1", "2", "3"} <= set(s["per_cam"]), f"per_cam {s['per_cam']}")
            check(s["processed_fps"] > 10 and 0 < s["npu_busy"] < 1 and s["frames_per_call"] >= 1,
                  f"stat values proc={s['processed_fps']} busy={s['npu_busy']} fpc={s['frames_per_call']} "
                  f"p50={s['e2e_p50_ms']}")

            hr = s.get("hook_runs", {})
            el = time.monotonic() - t_cams
            check("face_det" not in hr and "face_emb" not in hr, f"real crop models are not placeholders: {hr}")
            check(1 <= hr.get("scene_cls", 0) <= el + 3, f"lowfps placeholder at its fps ({hr.get('scene_cls')})")
            cr = s.get("crop", {})
            fd, fe = cr.get("face_det", {}), cr.get("face_emb", {})
            check(num(s.get("crop_runs_s")) and s["crop_runs_s"] > 0 and num(s.get("crop_npu_busy"))
                  and s.get("crop_dropped") == 0, f"crop stats runs/s {s.get('crop_runs_s')} busy "
                                                  f"{s.get('crop_npu_busy')} dropped {s.get('crop_dropped')}")
            check(fd.get("items", 0) >= 10 and fd.get("out", 0) >= 10 and fd.get("calls", 0) >= 1
                  and fe.get("items", 0) >= 10 and fe.get("items", 0) <= fd.get("out", 0),
                  f"face_det {fd} -> face_emb {fe}")
        print("update / del / bad input")
        since = time.monotonic()
        eng.send({"cmd": "camera", "id": "1", "url": str(h264), "codec": "h264", "width": 1280, "height": 720,
                  "fps": 10, "models": ["person_det"], "classes": {"person_det": ["person"]}, "conf": 0.5})
        time.sleep(2)
        check(not eng.select("camstate", since, cam="1"), "config-only update does not restart the decoder")
        b1u = eng.select("boxes", since + 0.5, cam="1")
        check(bool(b1u) and all(o["cls"] == "person" for b in b1u for o in b["objs"]),
              "lowfps model removed by update -> only person")
        eng.send({"cmd": "del", "id": "2"})
        check(eng.wait(lambda: eng.select("camstate", since, cam="2", up=False), 3), "del -> camstate down")
        time.sleep(1)
        t_del = time.monotonic()
        time.sleep(1.5)
        check(not eng.select("boxes", t_del, cam="2"), "no boxes after del")
        eng.send("this is not json")
        eng.send({"cmd": "bogus"})
        eng.send({"cmd": "camera", "id": "4"})
        check(eng.wait(lambda: len([m for m in eng.select("log", since) if m["level"] == "warn"]) >= 3, 3),
              "bad json / unknown cmd / bad camera -> log warn")
        eng.send({"cmd": "camera", "id": "1", "url": str(h264), "codec": "h264", "width": 1280, "height": 720,
                  "fps": 5, "models": ["person_det"], "conf": 0.5})
        check(eng.wait(lambda: eng.select("camstate", since, cam="1", up=True), 10), "fps change restarts decode")

        if args.rtsp:
            print(f"live rtsp {args.rtsp}")
            since = time.monotonic()
            eng.send({"cmd": "camera", "id": "r1", "url": args.rtsp, "codec": "h264", "width": 1920, "height": 1080,
                      "fps": 10, "models": ["person_det"]})
            eng.send({"cmd": "camera", "id": "r2", "url": args.rtsp, "fps": 10, "models": ["person_det"]})
            check(eng.wait(lambda: eng.select("camstate", since, cam="r1", up=True), 20), "rtsp cam r1 up")
            check(eng.wait(lambda: eng.select("camstate", since, cam="r2", up=True), 25), "rtsp cam r2 (probed) up")
            m1 = time.monotonic()
            time.sleep(5)
            for cid in ("r1", "r2"):
                bs = eng.select("boxes", m1, cam=cid)
                check(len(bs) >= 5 * 7, f"rtsp cam {cid}: {len(bs) / 5:.1f} boxes/s, w/h {bs[0]['w'] if bs else '?'}x"
                                        f"{bs[0]['h'] if bs else '?'}")
                eng.send({"cmd": "del", "id": cid})

        print("quit")
        eng.send({"cmd": "quit"})
        try:
            rc = eng.p.wait(10)
        except subprocess.TimeoutExpired:
            rc = None
            eng.p.kill()
        check(rc == 0, f"exit code {rc}")
        time.sleep(0.5)
        left = subprocess.run(["pgrep", "-f", str(h264)], capture_output=True, text=True).stdout.split()
        left += subprocess.run(["pgrep", "-f", "ffprobe"], capture_output=True, text=True).stdout.split()
        check(not left, f"no ffmpeg/ffprobe left behind {left}")
        check(not eng.bad, f"every stdout line is valid ({len(eng.bad)} bad: {eng.bad[:3]})")
        counts = defaultdict(int)
        for _, m in eng.msgs:
            counts[m["t"]] += 1
        print(f"  messages: {dict(counts)} in {time.monotonic() - t0:.1f} s")

        print("crop queue overflow (--crop-queue 2, --crop-batch-wait-ms 1500, face_det B8 only)")
        eng2 = Engine([args.bin, "--sw-decode", "--stat-interval", "1", "--snap-dir", str(snapdir),
                       "--crop-queue", "2", "--crop-batch-wait-ms", "1500"])
        try:
            eng2.send({"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame",
                       "files": {"8": str(models / "p_b8.cix")}, "input": {"width": 640, "height": 384},
                       "classes": ["person"]})
            eng2.send({"cmd": "model", "id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person"],
                       "files": {"8": str(models / "face_b8.cix")}})
            eng2.send({"cmd": "camera", "id": "1", "url": str(h264), "codec": "h264", "width": 1280, "height": 720,
                       "fps": 10, "models": ["person_det"], "crop_models": ["face_det"]})
            check(eng2.wait(lambda: any(m.get("crop_dropped", 0) > 0 for m in eng2.select("stat")), 10),
                  "crops dropped when the crop queue overflows")
            st2 = eng2.select("stat")
            if st2:
                check(st2[-1]["crop"]["face_det"]["queue"] <= 2, f"queue bounded: {st2[-1]['crop']}")
            check(eng2.wait(lambda: any(m["processed_fps"] >= 8 for m in eng2.select("stat")), 5),
                  f"frames keep flowing ({[m['processed_fps'] for m in eng2.select('stat')]} fps)")
            check(eng2.wait(lambda: eng2.select("attr", kind="face_det"), 5), "partial batch runs after the wait")
            eng2.send({"cmd": "quit"})
            check(eng2.p.wait(10) == 0, "second engine exit code 0")
            check(not eng2.bad, f"every stdout line is valid ({eng2.bad[:3]})")
        finally:
            if eng2.p.poll() is None:
                eng2.p.kill()
    finally:
        if eng.p.poll() is None:
            eng.p.kill()
        for v in (h264, hevc):  # never leave decoders of the test videos behind
            subprocess.run(["pkill", "-f", str(v)], capture_output=True)
        if FAILURES:
            print("--- engine stderr (tail) ---")
            print("\n".join(eng.stderr[-30:]))
        if args.stderr_out:
            time.sleep(0.3)
            Path(args.stderr_out).write_text("\n".join(eng.stderr) + "\n")
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"kept {tmp}")
    print(f"\n{'FAILED' if FAILURES else 'PASSED'}: {len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
