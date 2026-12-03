#!/usr/bin/env python3
"""Engine capacity bench: run aibox-engine standalone (aibox-core stopped) with N copies of one clip as cameras and
one detector, report decode/processed fps, NPU busy, frame drops, latency and memory.

  capbench.py --engine BIN --models-dir DIR --manifest manifest.yaml --clip FILE --cams N [--model vehicle_det]
              [--fps 15] [--secs 60] [-- extra engine args]

Memory: MemAvailable drop from before the engine started (whole box: engine heap, VPU dma-bufs, stage-1 ffmpeg).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import yaml


def meminfo(key):
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--cams", type=int, required=True)
    ap.add_argument("--model", default="vehicle_det")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--secs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()

    man = yaml.safe_load(open(a.manifest))
    spec = next(m for m in man["models"] if m["id"] == a.model)
    files = {str(k): os.path.join(a.models_dir, v) for k, v in spec["files"].items()}
    mcmd = {"cmd": "model", "id": spec["id"], "type": spec["type"], "stage": spec.get("stage", "frame"), "files": files}
    for k in ("input", "output", "classes", "class_quality", "fps"):
        if k in spec:
            mcmd[k] = spec[k]

    avail0 = meminfo("MemAvailable")
    env = dict(os.environ, LD_LIBRARY_PATH="/usr/share/cix/lib/onnxruntime:/usr/share/cix/lib")
    p = subprocess.Popen([a.engine] + a.extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, env=env)
    stats, logs = [], []

    def rd_out():
        for line in p.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("t") == "stat":
                stats.append((time.time(), m))
            elif m.get("t") == "log":
                logs.append(m.get("msg", ""))

    def rd_err():
        for line in p.stderr:
            logs.append(line.strip())

    threading.Thread(target=rd_out, daemon=True).start()
    threading.Thread(target=rd_err, daemon=True).start()

    def send(o):
        p.stdin.write(json.dumps(o) + "\n")
        p.stdin.flush()

    send(mcmd)
    time.sleep(3)
    for i in range(a.cams):
        send({"cmd": "camera", "id": f"b{i + 1}", "url": a.clip, "codec": "h264", "width": 1920, "height": 1080,
              "src_fps": 15, "fps": a.fps, "models": [a.model], "model_fps": {a.model: a.fps}, "crop_models": [],
              "lowfps_models": [], "conf": 0.3})
        time.sleep(0.2)
    time.sleep(a.warmup)
    t0 = time.time()
    amin = meminfo("MemAvailable")
    while time.time() - t0 < a.secs:
        time.sleep(1)
        amin = min(amin, meminfo("MemAvailable"))
    win = [m for t, m in stats if t >= t0]
    send({"cmd": "quit"})
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()

    def avg(k):
        v = [m.get(k) for m in win if isinstance(m.get(k), (int, float))]
        return sum(v) / len(v) if v else float("nan")

    last = win[-1] if win else {}
    pc = last.get("per_cam", {})
    decs = sorted(c.get("decode", "?") for c in pc.values())
    procs = [c.get("proc", 0) for c in pc.values()]
    used = (avail0 - amin) / 1024
    print(json.dumps({
        "cams": a.cams, "fps": a.fps, "extra": a.extra, "up": last.get("up"),
        "decode_modes": {d: decs.count(d) for d in set(decs)},
        "proc_fps_total": round(avg("processed_fps"), 1), "dec_fps_total": round(avg("decoded_fps"), 1),
        "proc_min_cam": round(min(procs), 2) if procs else None,
        "npu_busy": round(avg("npu_busy"), 3), "lat_p50": round(avg("e2e_p50_ms"), 1), "lat_p95": round(avg("e2e_p95_ms"), 1),
        "queue_dropped": last.get("queue_dropped"), "cpu": last.get("cpu"),
        "mem_used_mb": round(used), "mem_per_cam_mb": round(used / a.cams, 1),
        "mem_available_min_mb": round(amin / 1024),
    }))
    bad = [l for l in logs if "warn" in l.lower() or "error" in l.lower()]
    for l in bad[:8]:
        print("  log:", l[:200])


if __name__ == "__main__":
    main()
