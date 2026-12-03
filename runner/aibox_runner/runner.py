"""Runner orchestration: API config -> engine desired state + rule sets; engine messages -> rules -> events/MQTT."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .api import ApiClient, ApiError
from .attendance import AttendanceStore
from .capabilities import CameraPlan, model_command, plan_camera
from .config import Settings
from .counters import CounterStore
from .engine import EngineManager
from .events import EventPipeline
from .faces import FaceEnroller, embedding_models
from .mqtt import LiveView, MqttBus
from .protocol import Attr, Boxes, CamState, Message, ModelsMsg, Stat
from .rules import FACE_CLASSES, RULE_TYPES, CameraRules, Rule, RuleContext, build_rule, rule_requires

LOG = logging.getLogger("aibox.runner")


AUTO_FPS_MAX = 25.0
PROBE_TTL_S = 3600.0


def _rate(v: Any) -> float:
    """ffprobe r_frame_rate ("25/1", "30000/1001") -> fps; 0 when unknown."""
    try:
        num, _, den = str(v or "").partition("/")
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0
    return round(fps, 3) if 0 < fps < 240 else 0.0


def _truthy(v: Any, default: bool = True) -> bool:
    return default if v is None else bool(v)


SHOT_MAX_AGE_S = 120.0


def sweep_shots(snap_dir: str, max_age_s: float = SHOT_MAX_AGE_S) -> int:
    """Delete best-moment snaps ("shot-*.jpg") nobody collected: in flight when the runner restarted, or a lost
    reply. Normal shots are used or discarded within seconds."""
    n = 0
    now = time.time()
    try:
        for p in Path(snap_dir).glob("shot-*.jpg"):
            try:
                if now - p.stat().st_mtime > max_age_s:
                    p.unlink()
                    n += 1
            except OSError:
                pass
    except OSError:
        pass
    return n


def plate_interval(raw_rules: list[dict[str, Any]]) -> float | None:
    """Engine plate read interval for a camera: faster only when every rule reading plates there has a zone (the
    engine then reads just the vehicles inside it); any whole-frame plate reader keeps the engine default."""
    vals = []
    for r in raw_rules:
        if "plate:read" not in rule_requires(r):
            continue
        f = getattr(RULE_TYPES.get(str(r.get("type"))), "plate_interval_for", None)
        v = f(r.get("config") if isinstance(r.get("config"), dict) else {}) if f else None
        if not v:
            return None
        vals.append(float(v))
    return min(vals) if vals else None


class Runner:
    def __init__(self, settings: Settings, *, api: ApiClient | None = None, engine: EngineManager | None = None,
                 mqtt: MqttBus | None = None, probe: bool = True):
        self.s = settings
        self.stop_event = threading.Event()
        self.config_changed = threading.Event()
        self.state_dir = Path(settings.spool_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.api = api or ApiClient(settings.api_url, token=settings.worker_token, username=settings.username,
                                    password=settings.password, timeout=settings.api_timeout)
        self.engine = engine or EngineManager(settings.engine_cmd, on_message=self.on_message,
                                              stop_event=self.stop_event)
        self.mqtt = mqtt or MqttBus(settings.mqtt_host, settings.mqtt_port, username=settings.mqtt_user,
                                    password=settings.mqtt_pass, prefix=settings.topic_prefix,
                                    on_config_changed=self.config_changed.set, enabled=settings.mqtt_enabled)
        self.liveview = LiveView(min_conf=settings.min_display_conf)
        self.events = EventPipeline(self.state_dir / "events", engine=self.engine, camera_info=self.camera_info,
                                    send=self.api.post_event, stop_event=self.stop_event,
                                    snap_timeout=settings.snap_timeout_s, box_at=self._box_at)
        self.counters = CounterStore(self.state_dir / "counters", send=getattr(self.api, "post_counters", None))
        self.attendance = AttendanceStore(self.state_dir / "attendance", send=getattr(self.api, "post_attendance", None))
        self.faces = FaceEnroller(self.api, self.engine, settings.snap_dir)
        self.probe_enabled = probe
        self._probe_cache: dict[str, list] = self._load_json("probe.json", {})
        self._lock = threading.RLock()
        self.config: dict[str, Any] = {}
        self.cameras: dict[str, dict[str, Any]] = {}
        self.rule_sets: dict[str, CameraRules] = {}
        self.plans: dict[str, CameraPlan] = {}
        self._rule_objs: dict[str, tuple[str, Rule]] = {}
        self._failed_seen: dict[str, str] = {}
        self.cam_state: dict[str, dict[str, Any]] = {}
        self.last_stat: dict[str, Any] = {}
        self.config_ok_at: float | None = None

    # ------------------------------------------------------------------ persistence
    def _load_json(self, name: str, default: Any) -> Any:
        try:
            return json.loads((self.state_dir / name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    def _save_json(self, name: str, value: Any) -> None:
        tmp = self.state_dir / f".{name}.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, self.state_dir / name)

    def camera_info(self, cid: str) -> dict[str, Any] | None:
        return self.cameras.get(str(cid))

    # ------------------------------------------------------------------ config
    def refresh_config(self) -> bool:
        try:
            cfg = self.api.get_config()
        except ApiError as exc:
            LOG.warning("runtime config unavailable (%s)", exc)
            if not self.config:
                cached = self._load_json("config.json", None)
                if cached:
                    LOG.warning("using cached runtime config (version %s)", cached.get("version"))
                    self.apply_config(cached)
            return False
        self.config_ok_at = time.time()
        try:
            self._save_json("config.json", cfg)
        except OSError:
            pass
        self.apply_config(cfg)
        return True

    def _probe(self, url: str) -> tuple[int, int, str, float] | None:
        """(width, height, codec, source fps; 0 = unknown)."""
        cached = self._probe_cache.get(url)
        # entries from before the fps field, and entries older than PROBE_TTL_S (the source behind a go2rtc
        # restream URL can change its rate or resolution) are probed again
        if cached and len(cached) >= 5 and time.time() - float(cached[4]) < PROBE_TTL_S:
            return tuple(cached[:4])
        if not self.probe_enabled or not url.lower().startswith(("rtsp://", "rtsps://")) or not shutil.which("ffprobe"):
            return None
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-select_streams", "v:0",
                                  "-show_entries", "stream=width,height,codec_name,r_frame_rate", "-of", "json", url],
                                 capture_output=True, timeout=10, check=True).stdout
            st = json.loads(out)["streams"][0]
            info = (int(st["width"]), int(st["height"]), str(st.get("codec_name") or ""), _rate(st.get("r_frame_rate")))
        except Exception as exc:
            LOG.warning("probe failed for %s: %s", url, exc)
            return None
        self._probe_cache[url] = [*info, time.time()]
        try:
            self._save_json("probe.json", self._probe_cache)
        except OSError:
            pass
        return info

    def apply_config(self, cfg: dict[str, Any]) -> None:
        ev_cfg = ((cfg.get("settings") or {}).get("events") or {}) if isinstance(cfg.get("settings"), dict) else {}
        self.events.image_mode = "person_crop" if ev_cfg.get("image") == "person_crop" else "overview"
        try:
            self.events.crop_max_side = max(128, min(1920, int(ev_cfg.get("crop_max_side") or 480)))
        except (TypeError, ValueError):
            self.events.crop_max_side = 480
        with self._lock:
            self.config = cfg
            ctx = RuleContext(employees=list(cfg.get("employees") or []), plates=list(cfg.get("plates") or []))
            models = [m for m in cfg.get("models") or [] if isinstance(m, dict) and m.get("id")]
            by_model = {str(m["id"]): m for m in models}
            cams = {str(c["id"]): c for c in cfg.get("cameras") or [] if isinstance(c, dict) and c.get("id") is not None}
            rules_by_cam: dict[str, list[dict[str, Any]]] = {}
            for r in cfg.get("rules") or []:
                if not isinstance(r, dict) or not _truthy(r.get("is_enabled")):
                    continue
                rules_by_cam.setdefault(str(r.get("camera_id")), []).append(r)
            unavailable = set(self.engine.failed)

            active = {cid: c for cid, c in cams.items()
                      if _truthy(c.get("is_active")) and c.get("rtsp_url") and rules_by_cam.get(cid)}
            # product limit (the API enforces it too): a box runs at most AIBOX_MAX_CAMERAS cameras, lowest ids first
            limit = self.s.max_cameras
            if limit > 0 and len(active) > limit:
                keep = sorted(active, key=lambda k: (int(k) if str(k).isdigit() else 1 << 30, str(k)))[:limit]
                LOG.warning("%d active cameras, running only %d (limit): %s", len(active), limit, ",".join(keep))
                active = {k: active[k] for k in keep}
            need_probe = [c for c in active.values() if not (c.get("codec") and c.get("width") and c.get("height"))]
            probes: dict[str, Any] = {}
            if need_probe:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for c, info in zip(need_probe, pool.map(lambda c: self._probe(str(c["rtsp_url"])), need_probe)):
                        probes[str(c["id"])] = info

            # stream info for /runtime/status (the web shows codec/resolution per camera)
            self.stream_info = {}
            for cid, c in active.items():
                info = probes.get(cid)
                if info:
                    self.stream_info[cid] = {"width": info[0], "height": info[1], "codec": info[2], "src_fps": info[3]}
                elif c.get("width") and c.get("height"):
                    self.stream_info[cid] = {"width": c.get("width"), "height": c.get("height"), "codec": c.get("codec")}
            cam_cmds: dict[str, dict[str, Any]] = {}
            used_models: dict[str, dict[str, Any]] = {}
            new_sets: dict[str, CameraRules] = {}
            new_objs: dict[str, tuple[str, Rule]] = {}
            self.plans = {}
            for cid, cam in active.items():
                raw_rules = rules_by_cam[cid]
                plan = plan_camera(cam, raw_rules, models, unavailable)
                self.plans[cid] = plan
                if plan.missing:
                    LOG.warning("camera %s: no model for %s", cid, ", ".join(plan.missing))
                for mid in plan.model_ids:
                    used_models[mid] = by_model[mid]
                cmd: dict[str, Any] = {"cmd": "camera", "id": cid, "url": str(cam["rtsp_url"])}
                info = probes.get(cid)
                if cam.get("codec") and cam.get("width") and cam.get("height"):
                    cmd.update(codec=cam["codec"], width=int(cam["width"]), height=int(cam["height"]))
                elif info:
                    cmd.update(width=info[0], height=info[1], codec=info[2])
                src_fps = info[3] if info else 0.0
                if src_fps > 0:
                    cmd["src_fps"] = src_fps  # the engine decodes low-fps H.264 on the CPU (lower latency than the VPU)
                # fps 0 = "theo camera": every source frame, capped at AUTO_FPS_MAX (also when the rate is unknown), or
                # lower when a rule asks for it (face / plate functions: 15)
                caps = [getattr(RULE_TYPES.get(str(r.get("type"))), "auto_fps_max", None) for r in raw_rules]
                auto_max = min([AUTO_FPS_MAX] + [float(c) for c in caps if c])
                fps = plan.fps if plan.fps > 0 else (min(src_fps, auto_max) if src_fps > 0 else auto_max)
                cmd.update(fps=fps, models=plan.models, crop_models=plan.crop_models,
                           lowfps_models=plan.lowfps_models, classes=plan.classes, conf=plan.conf)
                # a rule may need more decoded pixels than the engine default (plates: 1080p reads ~17 % more cars)
                snaps = [getattr(RULE_TYPES.get(str(r.get("type"))), "decode_snap", None) for r in raw_rules]
                snaps = [s for s in snaps if s]
                if snaps:
                    cmd["snap"] = list(max(snaps, key=lambda s: s[0] * s[1]))
                pi = plate_interval(raw_rules)
                if pi:
                    cmd["plate_interval_s"] = pi
                if plan.model_ids:
                    cam_cmds[cid] = cmd
                objs: list[Rule] = []
                for r in raw_rules:
                    rid = str(r.get("id"))
                    sig = json.dumps({k: r.get(k) for k in ("type", "camera_id", "config", "requires", "name")},
                                     sort_keys=True, default=str)
                    old = self._rule_objs.get(rid)
                    if old and old[0] == sig:
                        obj = old[1]
                        obj.set_context(ctx)
                    else:
                        obj = build_rule(r, ctx)
                        if obj is None:
                            continue
                    obj.counters = self.counters
                    if hasattr(obj, "attendance"):
                        obj.attendance = self.attendance
                    new_objs[rid] = (sig, obj)
                    objs.append(obj)
                new_sets[cid] = CameraRules(cid, objs)
                old_rs = self.rule_sets.get(cid)
                if old_rs is not None:  # keep the track history (event bbox redraw) and first-seen times
                    new_sets[cid].history = old_rs.history
                    new_sets[cid]._first_seen = old_rs._first_seen
            # EVERY model in the config is sent to the engine: the API marks a model available only after the runner
            # reports it in models_loaded (lazy per-rule loading would deadlock); also needed for face enrollment.
            for m in models:
                used_models.setdefault(str(m["id"]), m)
            self.cameras = cams
            self.rule_sets = new_sets
            self._rule_objs = new_objs
            model_cmds = {mid: model_command(m, self.s.models_dir) for mid, m in used_models.items()}
        self.engine.apply(model_cmds, cam_cmds)
        LOG.info("config v%s: %d cameras running (%s), %d rules, models %s", cfg.get("version"), len(cam_cmds),
                 ", ".join(cam_cmds) or "-", len(new_objs), ", ".join(model_cmds) or "-")

    SKIP_RESEND_S = 5.0

    def _sync_skip_crop(self, cam: str, rs) -> None:
        """Tell the engine which person tracks are already identified (no more face det/embedding for them).
        Sent when the set changes, and again every SKIP_RESEND_S (a camera restart in the engine forgets it)."""
        if not rs.face_rules:
            return
        sent = getattr(self, "_skip_sent", None)
        if sent is None:
            sent = self._skip_sent = {}
        now = time.monotonic()
        for cls in FACE_CLASSES:  # person boxes (coco6) or head boxes (head detector): track ids are per class
            tracks = rs.known_tracks(cls)
            prev = sent.get((cam, cls))
            if prev and prev[0] == tracks and now - prev[1] < self.SKIP_RESEND_S:
                continue
            if self.engine._send({"cmd": "skip_crop", "id": cam, "cls": cls, "tracks": tracks}):
                sent[(cam, cls)] = (tracks, now)

    def _sync_crop_only(self, cam: str, rs, objs) -> None:
        """Tell the engine which vehicle tracks to read plates for (crop_only; plate rules with a zone read only the
        vehicles inside it). Sent per class when it changes, a list again every SKIP_RESEND_S (a camera restart in the
        engine forgets it); a class going back to "every track" is cleared once."""
        sent = getattr(self, "_only_sent", None)
        if sent is None:
            sent = self._only_sent = {}
        prev = sent.setdefault(cam, {})
        want = (rs.crop_only(objs) if rs is not None else None) or {}
        now = time.monotonic()
        for cls in sorted(set(want) | set(prev)):
            tracks = want.get(cls)
            old = prev.get(cls)
            if tracks is None and (old is None or old[0] is None):
                continue  # unrestricted, and the engine already knows (or never had a list)
            if old and old[0] == tracks and (tracks is None or now - old[1] < self.SKIP_RESEND_S):
                continue
            if self.engine._send({"cmd": "crop_only", "id": cam, "cls": cls, "tracks": tracks}):
                prev[cls] = (tracks, now)

    def _box_at(self, cam: str, keys, ts: int):
        rs = self.rule_sets.get(cam)
        return rs.box_at(keys, ts) if rs is not None else None

    def _sync_shots(self, cam: str, rs, attr: Attr | None = None) -> None:
        """Snapshots rules asked for at their best moment (plate rules: the best read inside the zone), sent right
        away; snaps they no longer need are deleted."""
        want, drop = rs.take_shots()
        for req in drop:
            self.engine.discard_snap(req)
        for rule, key in want:
            self._shot_n = getattr(self, "_shot_n", 0) + 1
            req = f"shot-{cam}-{rule.id}-{key[0]}-{key[1]}-{self._shot_n}"
            self.engine.send_snap(cam, req)
            raw = attr.raw if attr is not None else {}
            box = raw.get("box") if isinstance(raw.get("box"), dict) else None
            track = (attr.cls, attr.track) if attr is not None and attr.cls else None
            rule.set_shot(key, req, attr.ts if attr is not None and attr.ts else rs.last_ts, box, track)

    # ------------------------------------------------------------------ engine messages (engine reader thread)
    def on_message(self, msg: Message) -> None:
        if isinstance(msg, Boxes):
            rs = self.rule_sets.get(msg.cam)
            if rs is not None:
                for ev in rs.on_boxes(msg):
                    self.events.submit(ev)
            payload = self.liveview.build(msg, rs)
            if payload is not None:
                self.mqtt.publish_json(self.mqtt.metadata_topic(msg.cam), payload)
            if rs is not None:
                self._sync_skip_crop(msg.cam, rs)  # also when no face attrs arrive (skipped tracks send none)
                self._sync_shots(msg.cam, rs)
            self._sync_crop_only(msg.cam, rs, msg.objs)
        elif isinstance(msg, Attr):
            rs = self.rule_sets.get(msg.cam)
            if rs is not None:
                for ev in rs.on_attr(msg):
                    self.events.submit(ev)
                self._sync_shots(msg.cam, rs, msg)
                self._sync_skip_crop(msg.cam, rs)
        elif isinstance(msg, CamState):
            prev = self.cam_state.get(msg.cam, {}).get("up")
            self.cam_state[msg.cam] = {"up": msg.up, "restarts": msg.restarts, "error": msg.error}
            if prev != msg.up:
                (LOG.info if msg.up else LOG.warning)("camera %s %s (restarts %d)", msg.cam,
                                                      "up" if msg.up else "down", msg.restarts)
        elif isinstance(msg, Stat):
            self.last_stat = msg.data
        elif isinstance(msg, ModelsMsg):
            LOG.info("engine models loaded=%s failed=%s", msg.loaded, list(msg.failed))
            if msg.failed and msg.failed != self._failed_seen:
                self._failed_seen = dict(msg.failed)
                # re-plan without the failed models (another model may provide the capability)
                threading.Thread(target=lambda: self.config and self.apply_config(self.config),
                                 name="replan", daemon=True).start()

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        per_cam = self.last_stat.get("per_cam") or {}
        cameras = {}
        for cid in set(self.plans) | set(self.cam_state):
            st = self.cam_state.get(cid, {})
            pc = per_cam.get(cid) or {}
            cameras[cid] = {"up": bool(st.get("up", False)), "fps": pc.get("proc", 0), "decoded_fps": pc.get("dec", 0),
                            "restarts": st.get("restarts", 0), "error": st.get("error"),
                            "running": cid in self.engine.camera_ids()}
            si = getattr(self, "stream_info", {}).get(cid)
            if si:
                cameras[cid].update({"codec": si.get("codec"), "width": si.get("width"), "height": si.get("height"),
                                     "stream_fps": pc.get("dec", 0), "src_fps": si.get("src_fps") or 0})
        rules = {}
        for cid, plan in self.plans.items():
            rs = self.rule_sets.get(cid)
            for r in rs.rules if rs else []:
                rules[str(r.id)] = {"camera_id": cid, "type": r.type, "active": r._was_active,
                                    "missing": plan.rules_missing.get(str(r.id), [])}
        engine = {k: v for k, v in self.last_stat.items() if k != "per_cam"}
        engine.update(running=self.engine.running, restarts=self.engine.restarts)
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "runner_version": __version__,
            "config_version": self.config.get("version"),
            "engine": engine,
            "cameras": cameras,
            "models_loaded": list(self.engine.loaded),
            "models_failed": dict(self.engine.failed),
            "rules": rules,
            "events": self.events.metrics(),
            "attendance": self.attendance.metrics(),
            "mqtt": {"connected": self.mqtt.connected, "published": self.mqtt.published, "dropped": self.mqtt.dropped},
        }

    # ------------------------------------------------------------------ loops
    def _config_loop(self) -> None:
        while not self.stop_event.is_set():
            fired = self.config_changed.wait(self.s.config_poll_s if self.config_ok_at else 10.0)
            if self.stop_event.is_set():
                return
            if fired:
                self.config_changed.clear()
                self.stop_event.wait(0.5)  # debounce bursts of changes
                self.config_changed.clear()
            try:
                self.refresh_config()
            except Exception:
                LOG.exception("config refresh failed")

    def _status_loop(self) -> None:
        while not self.stop_event.wait(self.s.status_interval_s):
            st = self.status()
            try:
                self.api.post_status(st)
            except ApiError as exc:
                LOG.debug("status post failed: %s", exc)
            try:
                self._save_json("health.json", st)
            except OSError:
                pass
            sweep_shots(self.s.snap_dir)

    def _faces_loop(self) -> None:
        while not self.stop_event.wait(self.s.faces_poll_s):
            loaded = set(self.engine.loaded)
            emb = [m for m in embedding_models(self.config.get("models") or []) if str(m.get("id")) in loaded]
            if not emb:
                continue  # no embedding model loaded: the API keeps the photos pending / no_model
            try:
                posted = 0
                while not self.stop_event.is_set():  # drain the queue (100 employees x 2 photos = 10 batches)
                    n = self.faces.run_once(str(emb[0]["id"]))
                    posted += n
                    if n < self.faces.batch:
                        break
                if posted:
                    self.config_changed.set()  # pick up the new employee embeddings
            except ApiError as exc:
                LOG.debug("face enrollment: %s", exc)
            except Exception:
                LOG.exception("face enrollment failed")

    def _counters_loop(self) -> None:
        while not self.stop_event.wait(self.s.counters_interval_s):
            try:
                self.counters.flush()
            except Exception:
                LOG.exception("counter flush failed")

    def _attendance_loop(self) -> None:
        while not self.stop_event.wait(self.s.attendance_interval_s):
            try:
                self.attendance.flush()
            except Exception:
                LOG.exception("attendance flush failed")

    def run(self) -> None:
        self.mqtt.start()
        self.events.start()
        self.engine.start()
        self.refresh_config()
        for target in (self._config_loop, self._status_loop, self._faces_loop, self._counters_loop,
                       self._attendance_loop):
            threading.Thread(target=target, name=target.__name__.strip("_"), daemon=True).start()
        self.stop_event.wait()

    def shutdown(self) -> None:
        LOG.info("shutting down")
        self.stop_event.set()
        self.engine.stop()
        try:  # current partial minute too; whatever the API does not take stays spooled for the next start
            self.counters.flush(include_partial=True)
        except Exception:
            LOG.exception("final counter flush failed")
        try:
            self.attendance.flush()
        except Exception:
            LOG.exception("final attendance flush failed")
        self.mqtt.close()
        self.api.close()
