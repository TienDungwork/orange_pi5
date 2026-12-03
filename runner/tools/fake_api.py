#!/usr/bin/env python3
"""Minimal stand-in for the AI Box API's runtime endpoints (local runner testing without Postgres).

    python runner/tools/fake_api.py --port 8000 [--config demo_config.json] [--out var/fake_api]
    python -m aibox_runner --env-file NUL --engine-cmd "python runner/tools/fake_engine.py" --no-mqtt --spool-dir var/runner

Serves POST /api/v1/auth/login (any user), GET /api/v1/runtime/config, POST /api/v1/runtime/status,
POST /api/v1/events (stores JSON + JPEG under --out), GET /api/v1/runtime/pending-faces (empty),
POST /api/v1/runtime/face-embeddings, POST /api/v1/runtime/counters (appends to counters.jsonl).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SQUARE = [{"x": 0.25, "y": 0.3}, {"x": 0.75, "y": 0.3}, {"x": 0.75, "y": 0.95}, {"x": 0.25, "y": 0.95}]
DEMO = {
    "version": 1,
    "cameras": [{"id": 1, "code": "cam1", "name": "Demo 1", "rtsp_url": "rtsp://127.0.0.1:8554/restream/cam1",
                 "source_url": "rtsp://demo/1", "is_active": True, "fps": 10, "codec": "h264", "width": 1920,
                 "height": 1080}],
    "rules": [
        {"id": 1, "camera_id": 1, "type": "intrusion", "is_enabled": True,
         "config": {"polygon": SQUARE, "confidence": 0.5, "cooldown_s": 10}},
        {"id": 2, "camera_id": 1, "type": "line_cross", "is_enabled": True,
         "config": {"line": [{"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.95}], "direction": "both", "cooldown_s": 10}},
        {"id": 3, "camera_id": 1, "type": "illegal_parking", "is_enabled": True,
         "config": {"polygon": [{"x": 0.55, "y": 0.5}, {"x": 0.95, "y": 0.5}, {"x": 0.95, "y": 0.9},
                                {"x": 0.55, "y": 0.9}], "classes": ["car"], "dwell_s": 20}},
    ],
    "models": [
        {"id": "coco_det", "type": "yolo_det", "stage": "frame", "files": {"8": "coco_b8.cix"},
         "input": {"width": 640, "height": 384}, "output": {"format": "yolo11_normboxes_int8"},
         "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"],
         "provides": ["detect:person", "detect:bicycle", "detect:car", "detect:motorbike", "detect:bus",
                      "detect:truck"], "cost_ms": 3.0},
    ],
    "employees": [],
    "plates": [],
    "settings": {},
}


def make_handler(cfg: dict, out: str):
    class H(BaseHTTPRequestHandler):
        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):  # noqa: N802
            if self.path == "/api/v1/runtime/config":
                return self._json(200, cfg)
            if self.path == "/api/v1/runtime/pending-faces":
                return self._json(200, [])
            self._json(404, {"detail": "not found"})

        def do_POST(self):  # noqa: N802
            body = self._body()
            if self.path == "/api/v1/auth/login":
                return self._json(200, {"access_token": "fake-token", "token_type": "bearer"})
            if self.path == "/api/v1/runtime/status":
                with open(os.path.join(out, "status.json"), "w", encoding="utf-8") as f:
                    json.dump(body, f, ensure_ascii=False, indent=1)
                return self._json(200, {"ok": True})
            if self.path == "/api/v1/events":
                sid = str(body.get("source_event_id") or "event").replace("/", "_")
                img = body.pop("image_base64", None)
                if img:
                    with open(os.path.join(out, f"{sid}.jpg"), "wb") as f:
                        f.write(base64.b64decode(img))
                with open(os.path.join(out, f"{sid}.json"), "w", encoding="utf-8") as f:
                    json.dump(body, f, ensure_ascii=False, indent=1)
                print("EVENT", body.get("event_type"), body.get("details", {}).get("title"), flush=True)
                return self._json(201, {"id": sid})
            if self.path == "/api/v1/runtime/counters":
                with open(os.path.join(out, "counters.jsonl"), "a", encoding="utf-8") as f:
                    for it in body.get("items") or []:
                        f.write(json.dumps(it, ensure_ascii=False) + "\n")
                print("COUNTERS", len(body.get("items") or []), "item(s)", flush=True)
                return self._json(200, {"ok": True})
            if self.path == "/api/v1/runtime/face-embeddings":
                return self._json(200, {"ok": True})
            self._json(404, {"detail": "not found"})

        def log_message(self, *a):
            pass

    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", help="runtime config JSON (default: built-in demo)")
    ap.add_argument("--out", default="var/fake_api")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    cfg = json.load(open(a.config, encoding="utf-8")) if a.config else DEMO
    os.makedirs(a.out, exist_ok=True)
    print(f"fake API on http://{a.host}:{a.port} -> {a.out}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(cfg, a.out)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
