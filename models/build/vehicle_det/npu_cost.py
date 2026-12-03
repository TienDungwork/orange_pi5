#!/usr/bin/env python3
"""Per-frame NPU cost of one frame-stage detector in the real engine (the manifest cost_ms method):
N cameras of one clip, one model, stat lines -> cost_ms = npu_busy * 1000 / processed_fps.
Run on the box with aibox-core STOPPED (the NPU pool cannot hold a second engine's graphs), as user aibox:
  python3 npu_cost.py --engine /opt/aibox/engine/build/aibox-engine --clip /var/lib/aibox/loadmix/traffic.mp4 \\
      --variant 320x320:2=/path/b2.cix,4=/path/b4.cix,8=/path/b8.cix [--variant ...] [--cams 8 --fps 15]
A variant may carry the engine output format: --variant 320x320:veh2c:format=yolo11_dfl_int8,2=...,4=...,8=...
(default yolo11_dfl_p34 = the 2-level pi5 model; a 3-level YOLO11 such as veh2c needs yolo11_dfl_int8).
Each variant runs in a fresh engine: warm-up --warm s, then the mean over --stats stat lines (--interval s each)."""
import argparse, json, os, subprocess, sys, threading, time


def run_variant(a, name, files, fmt="yolo11_dfl_p34"):
    w, h = (int(v) for v in name.split(":")[0].split("x"))
    env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072", MALLOC_ARENA_MAX="2")
    # the CIX NOE runtime, as aibox-core starts the engine (core/src/engine.cpp): without it init_context fails
    libs = "/usr/share/cix/lib/onnxruntime:/usr/share/cix/lib"
    env["LD_LIBRARY_PATH"] = libs + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    p = subprocess.Popen([a.engine, "--stat-interval", str(a.interval)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
    msgs = []
    threading.Thread(target=lambda: [msgs.append(json.loads(l)) for l in p.stdout if l.startswith("{")],
                     daemon=True).start()
    send = lambda o: (p.stdin.write(json.dumps(o) + "\n"), p.stdin.flush())
    try:
        send({"cmd": "model", "id": "vehicle_det", "type": "yolo_det", "stage": "frame", "files": files,
              "input": {"width": w, "height": h, "layout": "NHWC", "dtype": "uint8", "letterbox": True},
              "output": {"format": fmt}, "classes": ["car", "motorbike"]})
        t0 = time.time()
        while time.time() - t0 < 30 and not any(m.get("t") == "models" and "vehicle_det" in m.get("loaded", [])
                                                or m.get("t") == "models" and m.get("failed") for m in msgs):
            time.sleep(0.2)
        mm = [m for m in msgs if m.get("t") == "models"]
        if not mm or "vehicle_det" not in mm[-1].get("loaded", []):
            return {"variant": name, "error": mm[-1].get("failed") if mm else "no models reply"}
        for i in range(a.cams):
            send({"cmd": "camera", "id": f"v{i}", "url": a.clip, "codec": a.codec, "fps": a.fps,
                  "models": ["vehicle_det"], "model_fps": {"vehicle_det": a.fps}})
        time.sleep(a.warm)
        n0 = sum(m.get("t") == "stat" for m in msgs)
        while sum(m.get("t") == "stat" for m in msgs) < n0 + a.stats and p.poll() is None:
            time.sleep(0.5)
        st = [m for m in msgs if m.get("t") == "stat"][n0:n0 + a.stats]
        busy = sum(s["npu_busy"] for s in st) / len(st)
        fps = sum(s["processed_fps"] for s in st) / len(st)
        return {"variant": name, "cost_ms": round(busy * 1000 / fps, 3), "npu_busy": round(busy, 4),
                "processed_fps": round(fps, 2), "decoded_fps": round(sum(s["decoded_fps"] for s in st) / len(st), 2),
                "frames_per_call": round(sum(s["frames_per_call"] for s in st) / len(st), 2),
                "dropped": st[-1].get("queue_dropped"), "e2e_p95_ms": st[-1].get("e2e_p95_ms")}
    finally:
        try:
            send({"cmd": "quit"})
            p.wait(10)
        except Exception:
            p.kill()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/opt/aibox/engine/build/aibox-engine")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--variant", action="append", required=True, help="WxH[:tag]:B=file,B=file")
    ap.add_argument("--cams", type=int, default=8)
    ap.add_argument("--codec", default="hevc", help="codec of --clip (h264 | hevc)")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--warm", type=float, default=15)
    ap.add_argument("--stats", type=int, default=3)
    ap.add_argument("--interval", type=float, default=8)
    a = ap.parse_args()
    for v in a.variant:
        name, spec = v.rsplit(":", 1) if v.count(":") >= 2 else v.split(":", 1)
        files = dict(kv.split("=", 1) for kv in spec.split(","))
        fmt = files.pop("format", "yolo11_dfl_p34")
        for k in range(8):  # right after aibox-core stops, NOE init_context fails until the NPU cluster is up again
            r = run_variant(a, name, files, fmt)
            if "init_context" not in str(r.get("error", "")):
                break
            time.sleep(4)
        print(json.dumps(r), flush=True)
