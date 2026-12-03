#!/usr/bin/env python3
"""Stress test of aibox-engine (fake-NPU build): many uncapped cameras sharing two detectors, model reloads
(input size change, failing file, back) while frames are in flight, camera churn. Asserts that every camera keeps
producing boxes in frame order, batching happens, and the engine exits cleanly.

    python3 engine/tests/stress_test.py [--bin engine/build-fake/aibox-engine] [--cams 12] [--seconds 20]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol_test as pt  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(pt.HERE.parent / "build-fake" / "aibox-engine"))
    ap.add_argument("--cams", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--npu-ms", type=float, default=None,
                    help="fake NPU ms per frame (e.g. 4 to saturate it and exercise queue drops)")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="aibox-stress-"))
    vids = Path(tempfile.gettempdir()) / "aibox-test-videos"
    vids.mkdir(exist_ok=True)
    h264 = vids / "h264_720p25.mp4"
    pt.make_video(h264, "h264", "1280x720", 25)
    for n in ("a_b2.cix", "a_b4.cix", "a_b8.cix", "b_b8.cix", "f_b1.cix", "f_b8.cix", "e_b8.cix"):
        (tmp / n).write_bytes(b"fake")

    def person(size=(640, 384), files=None):
        return {"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame",
                "files": files or {"2": str(tmp / "a_b2.cix"), "4": str(tmp / "a_b4.cix"), "8": str(tmp / "a_b8.cix")},
                "input": {"width": size[0], "height": size[1]}, "classes": ["person"]}

    coco = {"cmd": "model", "id": "coco_det", "type": "yolo_det", "stage": "frame",
            "files": {"8": str(tmp / "b_b8.cix")}, "input": {"width": 640, "height": 640},
            "classes": ["person", "car", "bicycle"]}

    def face(files=None):
        return {"cmd": "model", "id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person"],
                "files": files or {"1": str(tmp / "f_b1.cix"), "8": str(tmp / "f_b8.cix")}}

    emb = {"cmd": "model", "id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det",
           "files": {"8": str(tmp / "e_b8.cix")}}

    if args.npu_ms is not None:
        os.environ["AIBOX_FAKE_NPU_MS_PER_FRAME"] = str(args.npu_ms)
    eng = pt.Engine([args.bin, "--sw-decode", "--stat-interval", "2", "--snap-dir", str(tmp / "snap")])
    try:
        eng.send(person())
        eng.send(coco)
        eng.send(face())
        eng.send(emb)
        for i in range(args.cams):
            eng.send({"cmd": "camera", "id": f"s{i}", "url": str(h264), "codec": "h264", "width": 1280,
                      "height": 720, "fps": 0, "models": ["person_det"] + (["coco_det"] if i % 2 else []),
                      "crop_models": ["face_det", "face_emb"] if i % 3 == 0 else []})
        pt.check(eng.wait(lambda: len(eng.select("camstate", up=True)) >= args.cams, 20), "all cameras up")
        t_run = time.monotonic()
        steps = [person((640, 640)), person(files={"8": str(tmp / "missing.cix")}), person()]
        face_steps = [face({"8": str(tmp / "f_b8.cix")}), face({"1": str(tmp / "missing.cix")}), face()]
        for k, cmd in enumerate(steps):
            time.sleep(args.seconds / (len(steps) + 2))
            eng.send(cmd)
            eng.send(face_steps[k])  # face_det reload while crops are queued / in flight
            eng.send({"cmd": "del", "id": "s0"})
            eng.send({"cmd": "camera", "id": "s0", "url": str(h264), "codec": "h264", "width": 1280,
                      "height": 720, "fps": 0 if k % 2 == 0 else 12, "models": ["person_det", "coco_det"]})
        time.sleep(args.seconds / (len(steps) + 2))
        t_last = time.monotonic()
        time.sleep(4)
        for i in range(args.cams):
            bs = eng.select("boxes", t_last, cam=f"s{i}")
            min_fps = 5 if args.npu_ms is None else 1
            pt.check(len(bs) >= 4 * min_fps, f"cam s{i} still processing ({len(bs) / 4:.1f} fps after reloads)")
            allb = eng.select("boxes", t_run, cam=f"s{i}")
            # frame order within one decoder run (s0 is re-created, ts restarts are fine as long as increasing)
            pt.check(all(a["ts"] <= b["ts"] for a, b in zip(allb, allb[1:])), f"cam s{i} boxes in frame order")
        st = eng.select("stat", t_run)
        fpc = max((s["frames_per_call"] for s in st), default=0)
        pt.check(fpc > 1.5, f"batching: max frames_per_call {fpc}")
        fe = eng.select("attr", t_last, kind="face_emb")
        pt.check(len(fe) > 0, f"face_emb attrs after face_det reloads ({len(fe)} in 4 s)")
        pt.check(any("face_det" in m["failed"] for m in eng.select("models", t_run)), "failing face_det reload reported")
        drops = st[-1]["queue_dropped"] if st else 0
        print(f"  info stat: {st[-1] if st else None}")
        print(f"  info queue_dropped={drops}")
        models = eng.select("models", t_run)
        pt.check(any("person_det" in m["failed"] for m in models), "failing reload reported")
        pt.check("person_det" in models[-1]["loaded"], "person_det loaded again at the end")
        eng.send({"cmd": "quit"})
        try:
            rc = eng.p.wait(15)
        except subprocess.TimeoutExpired:
            rc = None
        pt.check(rc == 0, f"exit code {rc}")
        pt.check(not eng.bad, f"every stdout line is valid ({eng.bad[:3]})")
    finally:
        if eng.p.poll() is None:
            eng.p.kill()
        subprocess.run(["pkill", "-f", str(h264)], capture_output=True)
        if pt.FAILURES:
            print("\n".join(eng.stderr[-30:]))
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'FAILED' if pt.FAILURES else 'PASSED'}: {len(pt.FAILURES)} failure(s)")
    return 1 if pt.FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
