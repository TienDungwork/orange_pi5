#!/usr/bin/env python3
"""Python oracle for the replay comparison: feed a recorded engine stdout through the real runner
(runner/aibox_runner Runner.on_message, with stub API / engine / MQTT) and print the same JSON lines as
aibox-core-replay (apply / engine / lv / decided / event / attendance).

    python core/tools/replay_py.py --config cfg.json --input engine.jsonl > py.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time as _time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "runner"))

from aibox_runner import mqtt as mqtt_mod  # noqa: E402
from aibox_runner import runner as runner_mod  # noqa: E402
from aibox_runner.config import Settings  # noqa: E402
from aibox_runner.protocol import Attr, Boxes, parse_line  # noqa: E402
from aibox_runner.rules.base import source_event_id  # noqa: E402

CLOCK = [0.0]


class Clock:
    """time module stand-in: monotonic() is the replay clock (frame time) so resend timers are deterministic."""

    @staticmethod
    def monotonic():
        return CLOCK[0]

    def __getattr__(self, name):
        return getattr(_time, name)


class StubApi:
    def __init__(self, cfg):
        self.cfg = cfg

    def get_config(self):
        return self.cfg

    def post_event(self, p):
        pass

    def post_status(self, s):
        pass

    def post_attendance(self, items):
        pass

    def post_counters(self, items):
        pass

    def close(self):
        pass


class StubEngine:
    def __init__(self):
        self.models, self.cams, self.failed, self.loaded = {}, {}, {}, []
        self.running, self.restarts = True, 0
        self.sent = []

    def apply(self, models, cams):
        self.models, self.cams = models, cams

    def camera_ids(self):
        return set(self.cams)

    def _send(self, cmd):
        self.sent.append(cmd)
        return True

    def send_snap(self, cam, req):
        self.sent.append({"cmd": "snap", "id": cam, "req": req})

    def wait_snap(self, req, timeout):
        return None

    def discard_snap(self, req):
        self.sent.append({"cmd": "discard", "req": req})


class StubMqtt:
    connected, published, dropped = True, 0, 0

    def __init__(self):
        self.out = []

    def metadata_topic(self, cid):
        return f"aibox/camera/{cid}/metadata"

    def publish_json(self, topic, payload, qos=0):
        self.out.append(payload)


def p(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    runner_mod.time = Clock()
    mqtt_mod.time = Clock()
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    s = Settings()
    s.spool_dir = tempfile.mkdtemp(prefix="aibox-replay-py-")
    s.models_dir = "/var/lib/aibox/models"
    api, eng, mq = StubApi(cfg), StubEngine(), StubMqtt()
    r = runner_mod.Runner(s, api=api, engine=eng, mqtt=mq, probe=False)
    idx = [-1]

    def submit(ev):
        p({"k": "event", "i": idx[0], "source_event_id": source_event_id(ev), "rule_id": ev.rule_id,
           "rule_type": ev.rule_type, "event_type": ev.event_type, "severity": ev.severity, "title": ev.title,
           "camera_id": ev.camera_id, "track": ev.track, "cls": ev.cls, "ts": ev.ts, "conf": ev.conf,
           "label": ev.label, "notify": ev.notify, "crop": ev.crop, "bbox": ev.bbox, "extra": ev.extra,
           # C2: best-moment shot, the tracks of the vehicle (sorted: Python set order on ties), plate box
           "shot": ev.shot, "keys": sorted([list(k) for k in ev.keys]), "plate_ts": ev.plate_ts,
           "plate_box": ev.plate_box, "image_max_w": ev.image_max_w,
           "line": [list(p) for p in ev.line] if ev.line else None})

    r.events.submit = submit
    r.apply_config(cfg)
    p({"k": "apply", "cams": eng.cams, "models": eng.models})
    last: dict[str, tuple] = {}
    with open(a.input, encoding="utf-8") as f:
        for line in f:
            idx[0] += 1
            try:
                msg = parse_line(line)
            except Exception:
                p({"k": "bad_line", "i": idx[0]})
                continue
            if msg is None:
                continue
            if isinstance(msg, Boxes):
                CLOCK[0] = msg.ts / 1000.0
            elif isinstance(msg, Attr) and msg.ts:
                CLOCK[0] = msg.ts / 1000.0
            eng.sent.clear()
            mq.out.clear()
            r.on_message(msg)
            for cmd in eng.sent:
                p({"k": "engine", "i": idx[0], "cmd": cmd})
            for pl in mq.out:
                boxes = [[b["track_id"], b["label"], b["color"], b.get("identity")] for b in pl["bounding_boxes"]]
                p({"k": "lv", "i": idx[0], "cam": pl["camera_id"], "alert": pl["alert"], "boxes": boxes,
                   "texts": [t["text"] for t in pl["texts"]],
                   "shapes": [[s["rule_id"], s["label"], s["color"]] for s in pl["polygons"]]})
            for pl in mq.out:  # the exact bytes MqttBus.publish_json sends
                p({"k": "lvraw", "i": idx[0], "s": json.dumps(pl, ensure_ascii=False, separators=(",", ":"))})
            for cam in sorted(r.rule_sets):
                for rule in r.rule_sets[cam].face_rules:
                    for key, d in sorted(rule.decided.items()):
                        k = f"{cam}|{rule.id}|{key[0]}|{key[1]}"
                        sig = (d.get("status"), d.get("employee_id"))
                        if last.get(k) == sig:
                            continue
                        last[k] = sig
                        p({"k": "decided", "i": idx[0], "cam": cam, "rule_id": rule.id, "cls": key[0], "track": key[1],
                           "status": d.get("status"), "employee_id": d.get("employee_id"), "name": d.get("name"), "d": d})
    p({"k": "attendance", "records": r.attendance.records})
    for it in r.counters.take(include_partial=True):  # per-minute report buckets (line / samples / heatmap)
        p({"k": "counters", "item": it})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
