#!/usr/bin/env python3
"""Engine-level load test on the pi5 (aibox-core stopped): drive aibox-engine over stdin with N vehicle cameras
(vehicle_det + plate_det -> plate_ocr + vehicle_attr, no plate zone = every track) and M person cameras (coco6
person), count what comes out, sample the NPU / temperature. Stdlib + PyYAML only.
eng_load.py --veh 8 --veh-fps 20 --ppl 4 --ppl-fps 15 --warm 60 --secs 180 --out DIR"""
import argparse, json, os, subprocess, threading, time
from collections import Counter, defaultdict

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--veh", type=int, default=8)
ap.add_argument("--veh-fps", type=float, default=20)
ap.add_argument("--ppl", type=int, default=4)
ap.add_argument("--ppl-fps", type=float, default=15)
ap.add_argument("--warm", type=float, default=60)
ap.add_argument("--secs", type=float, default=180)
ap.add_argument("--engine", default="/opt/aibox/engine/build/aibox-engine")
ap.add_argument("--models", default="/var/lib/aibox/models")
ap.add_argument("--args", default="", help="extra engine args")
ap.add_argument("--out", required=True)
ap.add_argument("--snaps", type=float, default=0, help="snap requests per second (round robin over vehicle cameras)")
ap.add_argument("--keep-snaps", action="store_true")
ap.add_argument("--snap-dir", default="/dev/shm/aibox-bench-snaps")
ap.add_argument("--snap", default="", help="W,H decoded-frame bound per camera")
ap.add_argument("--zone", default="0.1,0.45,0.9,0.95", help="plate zone x0,y0,x1,y1 (track centre inside -> crop_only), 'none' = every track")
a = ap.parse_args()
SNAP = {"snap": [int(x) for x in a.snap.split(",")]} if a.snap else {}
os.makedirs(a.out, exist_ok=True)

SRC = "rtsp://192.168.1.198:28537/"
VEH = ["ve2", "ve3", "ve4", "ve5", "ve6"]  # 2688x1520 H.264 20 fps
man = {m["id"]: m for m in yaml.safe_load(open(os.path.join(a.models, "manifest.yaml")))["models"]}
need = ["vehicle_det", "plate_det", "plate_ocr", "vehicle_attr", "coco6_det"]

env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072", MALLOC_ARENA_MAX="2")
p = subprocess.Popen([a.engine, "--snap-dir", a.snap_dir] + a.args.replace("=", " ").split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=open(os.path.join(a.out, "engine.err"), "w"), text=True, bufsize=1, env=env)


send_mu = threading.Lock()


def send(o):
    with send_mu:
        p.stdin.write(json.dumps(o) + "\n")
        p.stdin.flush()


ZONE = None if a.zone == "none" else [float(x) for x in a.zone.split(",")]


for mid in need:
    m = dict(man[mid])
    m["files"] = {str(k): os.path.join(a.models, v) for k, v in m["files"].items()}
    m["cmd"] = "model"
    send(m)
for i in range(a.veh):
    send({"cmd": "camera", "id": f"v{i+1:02d}", "url": SRC + VEH[i % 5], "codec": "h264", "width": 2688, "height": 1520,
          "fps": a.veh_fps, "models": ["vehicle_det"], "crop_models": ["plate_det", "plate_ocr", "vehicle_attr"],
          "classes": {"vehicle_det": ["car", "motorbike"]}, "conf": 0.25, **SNAP})
for i in range(a.ppl):
    send({"cmd": "camera", "id": f"p{i+1:02d}", "url": SRC + VEH[(a.veh + i) % 5], "codec": "h264", "width": 2688,
          "height": 1520, "fps": a.ppl_fps, "models": ["coco6_det"], "classes": {"coco6_det": ["person"]}, "conf": 0.25, **SNAP})

lock = threading.Lock()
cnt = Counter()
boxes = Counter()
stats = []
first = {}
t0 = time.time()
measuring = threading.Event()


def reader():
    for line in p.stdout:
        try:
            o = json.loads(line)
        except Exception:
            continue
        t = o.get("t")
        with lock:
            if t == "models":
                first.setdefault("models", o)
            if t == "boxes" and ZONE and o["cam"].startswith("v"):
                inz = {"car": [], "motorbike": []}
                for b in o.get("objs", []):
                    cx, cy = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
                    if b.get("cls") in inz and ZONE[0] <= cx <= ZONE[2] and ZONE[1] <= cy <= ZONE[3]:
                        inz[b["cls"]].append(b["track"])
                for c, ids in inz.items():
                    send({"cmd": "crop_only", "id": o["cam"], "cls": c, "tracks": ids})
            if not measuring.is_set():
                continue
            if t == "boxes":
                boxes[o["cam"]] += 1
            elif t == "attr":
                k = o.get("kind")
                cnt[k] += 1
                if k == "plate" and o.get("text"):
                    cnt["plate_text"] += 1
                    plog.write(json.dumps({"t": round(time.time(), 2), "cam": o.get("cam"), "track": o.get("track"),
                                           "text": o.get("text"), "conf": o.get("conf"), "box": o.get("box")}) + chr(10))
            elif t == "snap":
                t0 = snap_sent.pop(o.get("req"), None)
                if t0 is not None:
                    snap_lat.append((time.time() - t0) * 1000.0)
                    snap_ok.append(bool(o.get("ok")))
                    if o.get("path"):
                        try:
                            snap_bytes.append(os.path.getsize(o["path"]))
                            None if a.keep_snaps else os.unlink(o["path"])
                        except OSError:
                            pass
            elif t == "stat":
                stats.append(o)


plog = open(os.path.join(a.out, "plates.jsonl"), "w", buffering=1)
snap_sent, snap_lat, snap_ok, snap_bytes = {}, [], [], []
threading.Thread(target=reader, daemon=True).start()


def snapper():
    k = 0
    while a.snaps > 0:
        time.sleep(1.0 / a.snaps)
        if not measuring.is_set():
            continue
        k += 1
        req = f"bench-{k}"
        snap_sent[req] = time.time()
        send({"cmd": "snap", "id": f"v{(k % max(1, a.veh)) + 1:02d}", "req": req})


threading.Thread(target=snapper, daemon=True).start()
samples = []


def sampler():
    while not stop.is_set():
        try:
            n = subprocess.run(["sudo", "cat", "/sys/kernel/debug/rknpu/load"], capture_output=True, text=True).stdout
            core = [int(x.split(":")[1].strip().rstrip("%,")) for x in n.split("Core")[1:]]
            temp = max(int(open(f).read()) for f in __import__("glob").glob("/sys/class/thermal/thermal_zone*/temp")) / 1000
            mem = [int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0] // 1024
            if measuring.is_set():
                samples.append((core, temp, mem))
        except Exception:
            pass
        time.sleep(1)


stop = threading.Event()
threading.Thread(target=sampler, daemon=True).start()
time.sleep(a.warm)
measuring.set()
tm = time.time()
time.sleep(a.secs)
measuring.clear()
dt = time.time() - tm
stop.set()
send({"cmd": "quit"})
try:
    p.wait(20)
except Exception:
    p.kill()


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


res = {"cfg": vars(a), "models": first.get("models"), "secs": dt}
veh = {k: v / dt for k, v in boxes.items() if k.startswith("v")}
ppl = {k: v / dt for k, v in boxes.items() if k.startswith("p")}
res["veh_fps"] = veh
res["ppl_fps"] = ppl
res["attr_per_s"] = {k: v / dt for k, v in cnt.items()}
if snap_lat:
    sl = sorted(snap_lat)
    res["snaps"] = {"sent_per_s": a.snaps, "answered": len(sl), "unanswered": len(snap_sent), "ok": sum(snap_ok),
                    "lat_p50_ms": round(sl[len(sl) // 2], 1), "lat_p95_ms": round(sl[int(len(sl) * 0.95)], 1),
                    "lat_max_ms": round(sl[-1], 1), "kb_mean": round(sum(snap_bytes) / max(1, len(snap_bytes)) / 1024)}
if samples:
    for c in range(3):
        res[f"npu{c}_p50_p90"] = (pct([s[0][c] for s in samples], .5), pct([s[0][c] for s in samples], .9))
    res["temp_max"] = max(s[1] for s in samples)
    res["memavail_min"] = min(s[2] for s in samples)
if stats:
    last = stats[-1]
    res["stat_last"] = {k: last.get(k) for k in ("npu_busy", "frames_per_call", "e2e_p50_ms", "e2e_p95_ms", "cpu",
                                                 "mem_avail_mb", "crop_runs_s", "crop_dropped", "crop_npu_busy", "crop")}
    res["npu_busy_p50"] = pct([s.get("npu_busy", 0) for s in stats], .5)
    res["e2e_p95_p50"] = pct([s.get("e2e_p95_ms", 0) for s in stats], .5)
json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in res if k not in ("models", "cfg")}, indent=1, default=str))
