"""Runner settings from environment (systemd EnvironmentFile=/etc/aibox/aibox.env) + CLI overrides.

Environment names (deploy contract):
  AIBOX_API_URL              http://127.0.0.1:8000
  AI_WORKER_USERNAME / AI_WORKER_PASSWORD   login via POST /api/v1/auth/login
  AIBOX_WORKER_TOKEN         optional static bearer token (skips login)
  AIBOX_MQTT_HOST / AIBOX_MQTT_PORT
  MQTT_USERNAME / MQTT_PASSWORD             (AIBOX_MQTT_USER / AIBOX_MQTT_PASS accepted as aliases)
  MQTT_TOPIC_PREFIX          aibox (AIBOX_MQTT_TOPIC_PREFIX alias)
  AIBOX_ENGINE_BIN           /opt/aibox/engine/build/aibox-engine
  AIBOX_MODELS_DIR           /var/lib/aibox/models
  AIBOX_SPOOL_DIR            /var/lib/aibox/runner
  AIBOX_MAX_CAMERAS          16 (falls back to MAX_CAMERAS; 0 = unlimited)
  AIBOX_SNAP_DIR             /dev/shm/aibox
  AIBOX_LOG_LEVEL            INFO
"""
from __future__ import annotations

import argparse
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ENV_FILE = "/etc/aibox/aibox.env"


def read_env_file(path: str | os.PathLike) -> dict[str, str]:
    """Minimal KEY=VALUE parser (comments, `export`, single/double quotes)."""
    out: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


@dataclass
class Settings:
    api_url: str = "http://127.0.0.1:8000"
    worker_token: str | None = None
    username: str | None = None
    password: str | None = None
    api_timeout: float = 10.0
    mqtt_host: str = "127.0.0.1"
    mqtt_port: int = 1883
    mqtt_user: str | None = None
    mqtt_pass: str | None = None
    topic_prefix: str = "aibox"
    mqtt_enabled: bool = True
    engine_cmd: list[str] = field(default_factory=lambda: ["/opt/aibox/engine/build/aibox-engine"])
    models_dir: str = "/var/lib/aibox/models"
    spool_dir: str = "/var/lib/aibox/runner"
    snap_dir: str = "/dev/shm/aibox"
    config_poll_s: float = 60.0
    status_interval_s: float = 10.0
    faces_poll_s: float = 30.0
    counters_interval_s: float = 60.0
    attendance_interval_s: float = 15.0
    max_cameras: int = 16             # product limit per box (0 = unlimited)
    snap_timeout_s: float = 2.0
    min_display_conf: float = 0.3
    log_level: str = "INFO"

    @classmethod
    def load(cls, argv: list[str] | None = None, environ: dict[str, str] | None = None) -> "Settings":
        p = argparse.ArgumentParser(prog="aibox_runner", description="ATIN AI Box runner")
        p.add_argument("--env-file", default=None, help=f"KEY=VALUE file (default {DEFAULT_ENV_FILE} if readable)")
        p.add_argument("--api-url")
        p.add_argument("--engine-cmd", help='engine command line, e.g. "python runner/tools/fake_engine.py"')
        p.add_argument("--fake-engine", help="path of a fake engine script (run with this Python)")
        p.add_argument("--models-dir")
        p.add_argument("--spool-dir")
        p.add_argument("--snap-dir")
        p.add_argument("--mqtt-host")
        p.add_argument("--mqtt-port", type=int)
        p.add_argument("--no-mqtt", action="store_true")
        p.add_argument("--log-level")
        args = p.parse_args(argv)

        env: dict[str, str] = {}
        env_file = args.env_file or DEFAULT_ENV_FILE
        env.update(read_env_file(env_file))
        env.update(environ if environ is not None else os.environ)  # process env wins over the file

        def g(*names: str, default: str | None = None) -> str | None:
            for n in names:
                v = env.get(n)
                if v not in (None, ""):
                    return v
            return default

        s = cls()
        s.api_url = (args.api_url or g("AIBOX_API_URL", default=s.api_url)).rstrip("/")
        s.worker_token = g("AIBOX_WORKER_TOKEN")
        s.username = g("AI_WORKER_USERNAME", "AIBOX_WORKER_USERNAME")
        s.password = g("AI_WORKER_PASSWORD", "AIBOX_WORKER_PASSWORD")
        s.mqtt_host = args.mqtt_host or g("AIBOX_MQTT_HOST", default=s.mqtt_host)
        s.mqtt_port = int(args.mqtt_port or g("AIBOX_MQTT_PORT", default=str(s.mqtt_port)))
        s.mqtt_user = g("MQTT_USERNAME", "AIBOX_MQTT_USER")
        s.mqtt_pass = g("MQTT_PASSWORD", "AIBOX_MQTT_PASS")
        s.topic_prefix = g("MQTT_TOPIC_PREFIX", "AIBOX_MQTT_TOPIC_PREFIX", default=s.topic_prefix).strip("/")
        s.mqtt_enabled = not args.no_mqtt
        if args.fake_engine:
            import sys
            s.engine_cmd = [sys.executable, args.fake_engine]
        elif args.engine_cmd:
            s.engine_cmd = shlex.split(args.engine_cmd, posix=os.name != "nt")
        else:
            s.engine_cmd = [g("AIBOX_ENGINE_BIN", default=s.engine_cmd[0])]
        s.models_dir = args.models_dir or g("AIBOX_MODELS_DIR", default=s.models_dir)
        s.spool_dir = args.spool_dir or g("AIBOX_SPOOL_DIR", default=s.spool_dir)
        s.max_cameras = int(g("AIBOX_MAX_CAMERAS", "MAX_CAMERAS", default=str(s.max_cameras)) or 0)
        s.snap_dir = args.snap_dir or g("AIBOX_SNAP_DIR", default=s.snap_dir)
        s.log_level = (args.log_level or g("AIBOX_LOG_LEVEL", default=s.log_level)).upper()
        return s
