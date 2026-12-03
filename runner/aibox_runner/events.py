"""Rule events -> engine snap -> annotated JPEG -> on-disk spool -> POST /api/v1/events with retry.

Every event is written to `<spool>/pending` first (payload .json + optional .jpg) and moved to `<spool>/sent`
only after the API accepted it; a 4xx answer moves it to `<spool>/rejected` (+ .error.txt) because resending
the same body cannot succeed. Survives API outages and runner restarts (same mechanism as zone-guard).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import queue
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .annotate import annotate, head_crop, object_crop, plate_crop
from .rules.base import Event, source_event_id

LOG = logging.getLogger("aibox.events")

__all__ = ["EventPipeline", "build_payload", "source_event_id", "iso_utc"]


def iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_payload(ev: Event, camera: dict[str, Any] | None, image_b64: str | None = None) -> dict[str, Any]:
    """ARCHITECTURE §6 event body."""
    camera = camera or {}
    payload: dict[str, Any] = {
        "source_event_id": source_event_id(ev),
        "camera_code": str(camera.get("code") or ev.camera_id),
        "ai_rule_id": ev.rule_id,
        "event_type": ev.event_type,
        "severity": ev.severity,
        "occurred_at": iso_utc(ev.ts),
        "details": {
            "title": ev.title,
            "rule_type": ev.rule_type,
            "track_id": ev.track,
            "class": ev.cls,
            "confidence": round(min(1.0, max(0.0, float(ev.conf))), 4),
            "bbox": ev.bbox,
            "extra": ev.extra,
        },
    }
    if image_b64:
        payload["image_base64"] = image_b64
    return payload


CROP_SUFFIX = ".crop.jpg"


def _files(path: Path) -> list[Path]:
    """The spool files of one event: payload .json, annotated .jpg, optional face crop."""
    return [path, path.with_suffix(".jpg"), path.with_suffix(CROP_SUFFIX)]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


class EventPipeline:
    def __init__(self, spool_dir: str | Path, *, engine, camera_info: Callable[[str], dict[str, Any] | None],
                 send: Callable[[dict[str, Any]], Any] | None, stop_event: threading.Event,
                 snap_timeout: float = 2.0, retry_s: float = 10.0, keep_sent: int = 200, max_pending: int = 2000,
                 jpeg_quality: int = 85, box_at: Callable[[str, list, int], dict[str, float] | None] | None = None):
        spool = Path(spool_dir)
        self.pending, self.sent, self.rejected = spool / "pending", spool / "sent", spool / "rejected"
        for d in (self.pending, self.sent, self.rejected):
            d.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.camera_info = camera_info
        self.send = send
        self.stop_event = stop_event
        self.snap_timeout = snap_timeout
        self.retry_s = retry_s
        self.keep_sent = keep_sent
        self.max_pending = max_pending
        self.quality = jpeg_quality
        self.box_at = box_at  # (camera, track keys, frame ts) -> the track's box in that frame
        self.realign: dict[str, int] = {}  # outcome counts (health.json events.realign)
        self.image_mode = "overview"  # settings.events.image (runtime config): overview | person_crop
        self.crop_max_side = 480
        self._queue: queue.Queue[tuple[Event, str]] = queue.Queue(maxsize=256)
        self._wake = threading.Event()
        self.created = self.uploaded = self.failed = self.skipped = self.no_image = 0
        self._threads = [threading.Thread(target=self._encode_loop, name="event-encode", daemon=True),
                         threading.Thread(target=self._upload_loop, name="event-upload", daemon=True)]

    def start(self) -> None:
        for t in self._threads:
            t.start()

    # ------------------------------------------------------------------ intake (engine reader thread)
    def submit(self, ev: Event) -> None:
        if ev.shot:
            req = ev.shot  # snapped earlier at the best moment (already requested)
        else:
            req = "ev-" + _safe(source_event_id(ev))
            if self.engine is not None:
                self.engine.send_snap(ev.camera_id, req)  # snap the newest frame right now
        try:
            self._queue.put_nowait((ev, req))
        except queue.Full:
            self.skipped += 1
            LOG.warning("event queue full, dropping rule=%s camera=%s", ev.rule_id, ev.camera_id)
        LOG.info("EVENT %s rule=%s camera=%s track=%s %s", ev.event_type, ev.rule_id, ev.camera_id, ev.track, ev.title)

    # ------------------------------------------------------------------ encode
    def _encode_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                ev, req = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.build(ev, req)
            except Exception:
                LOG.exception("failed to build event rule=%s camera=%s", ev.rule_id, ev.camera_id)

    def _snapshot(self, req: str) -> tuple[bytes | None, int | None]:
        if self.engine is None:
            return None, None
        snap = self.engine.wait_snap(req, self.snap_timeout)
        if snap is None or not snap.ok or not snap.path:
            return None, None
        try:
            return Path(snap.path).read_bytes(), snap.ts
        except OSError:
            return None, None
        finally:
            try:
                os.unlink(snap.path)
            except OSError:
                pass

    def _box_at(self, ev: Event, keys: list, ts: int, wait_s: float = 0.6) -> dict[str, float] | None:
        """The box of the event's track in the snapped frame. The snap shows the newest decoded frame, which the
        detector may not have finished yet: wait briefly for its boxes."""
        deadline = time.monotonic() + wait_s
        while True:
            b = self.box_at(ev.camera_id, keys, ts)
            if b is not None or time.monotonic() >= deadline or self.stop_event.is_set():
                return b
            time.sleep(0.03)

    def _realign(self, ev: Event, ts: int | None) -> None:
        """Redraw the bbox (and the plate box) at the frame the snapshot shows: the event's own box is from the frame
        the rule decided on, up to seconds earlier (a plate read arrives after the frame; a vehicle may already be
        gone), so drawn on the newest frame it missed the object."""
        if not ts or self.box_at is None:
            self._count("no_snap_ts" if self.box_at is not None else "off")
            return
        keys = list(ev.keys) or ([(ev.cls, ev.track)] if ev.cls and ev.track is not None else [])
        if not keys:
            self._count("no_track")
            return
        now_box = self._box_at(ev, keys, ts)
        self._count("ok" if now_box is not None else "track_not_in_frame")
        if now_box is None:
            if self.realign.get("track_not_in_frame", 0) <= 20:
                LOG.info("bbox realign: %s not in the snapped frame (snap ts %s, event ts %s, shot %s)",
                         keys, ts, ev.ts, bool(ev.shot))
            if ev.shot is None and ev.bbox is not None and abs(ts - ev.ts) > 500:
                ev.bbox = None  # the track is not in the snapped frame (gone): do not draw a box on empty road
                ev.plate_box = None
            return
        if ev.plate_box and ev.plate_ts:
            # the same track at both times (the vehicle's tracks of other classes have other box shapes)
            then = None
            for k in keys:
                b_now = self.box_at(ev.camera_id, [k], ts)
                b_then = self.box_at(ev.camera_id, [k], ev.plate_ts) if b_now else None
                if b_then:
                    now_box, then = b_now, b_then
                    break
            if then and then["w"] > 0 and then["h"] > 0:
                p = ev.plate_box
                sx, sy = now_box["w"] / then["w"], now_box["h"] / then["h"]
                ev.plate_box = {"x": round(now_box["x"] + (p["x"] - then["x"]) * sx, 4),
                                "y": round(now_box["y"] + (p["y"] - then["y"]) * sy, 4),
                                "w": round(p["w"] * sx, 4), "h": round(p["h"] * sy, 4)}
            else:
                ev.plate_box = None
        ev.bbox = now_box

    def _count(self, k: str) -> None:
        self.realign[k] = self.realign.get(k, 0) + 1

    def build(self, ev: Event, req: str) -> Path:
        raw, snap_ts = self._snapshot(req)
        if raw:
            try:
                self._realign(ev, snap_ts)
            except Exception:
                LOG.exception("bbox realign failed")
        jpeg = None
        if raw and self.image_mode == "person_crop" and ev.bbox:
            try:  # only the person / object: the event image is the crop, nothing else is stored
                jpeg = object_crop(raw, ev.bbox, label=ev.label, max_side=self.crop_max_side)
            except Exception:
                LOG.exception("object crop failed")
            if jpeg:
                ev.crop, ev.plate_box = False, None
        if raw and jpeg is None:
            try:
                jpeg = annotate(raw, ev, self.quality)
            except Exception:
                LOG.exception("annotate failed; sending the raw snapshot")
                jpeg = raw
        else:
            self.no_image += 1
        crop, crop_label = None, "face_crop"
        if raw and ev.crop and ev.bbox:
            try:
                crop = head_crop(raw, ev.bbox)
            except Exception:
                LOG.exception("face crop failed")
        elif raw and ev.plate_box:
            try:
                crop, crop_label = plate_crop(raw, ev.plate_box), "plate_crop"
            except Exception:
                LOG.exception("plate crop failed")
        payload = build_payload(ev, self.camera_info(ev.camera_id))
        if crop:
            payload["_crop_label"] = crop_label
        name = _safe(payload["source_event_id"])
        if jpeg:
            (self.pending / f"{name}.jpg").write_bytes(jpeg)
        if crop:
            (self.pending / f"{name}{CROP_SUFFIX}").write_bytes(crop)
        tmp = self.pending / f".{name}.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.pending / f"{name}.json")  # atomic: the uploader never sees half a file
        self.created += 1
        self._trim(self.pending, self.max_pending)
        self._wake.set()
        return self.pending / f"{name}.json"

    # ------------------------------------------------------------------ upload (oldest first)
    def _upload_loop(self) -> None:
        while not self.stop_event.is_set():
            if not self.upload_pending():
                self._wake.wait(1.0)
                self._wake.clear()

    def upload_pending(self) -> bool:
        """One pass over the spool. Returns False when idle or the API is down (caller waits)."""
        files = sorted(self.pending.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not files or self.send is None:
            return False
        for path in files:
            if self.stop_event.is_set():
                return False
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                jpg = path.with_suffix(".jpg")
                if jpg.exists() and not payload.get("image_base64"):
                    payload["image_base64"] = base64.b64encode(jpg.read_bytes()).decode("ascii")
                crop = path.with_suffix(CROP_SUFFIX)
                label = str(payload.pop("_crop_label", None) or "face_crop")
                if crop.exists() and not payload.get("media"):
                    payload["media"] = [{"content_base64": base64.b64encode(crop.read_bytes()).decode("ascii"),
                                         "content_type": "image/jpeg", "media_type": "crop", "label": label,
                                         "filename": f"{label}.jpg"}]
                self.send(payload)
            except Exception as exc:
                code = getattr(exc, "status_code", None)
                if code == 409:  # duplicate source_event_id: already stored
                    LOG.info("event %s already stored (409)", path.stem)
                else:
                    self.failed += 1
                    if not getattr(exc, "retryable", True) or isinstance(exc, (ValueError, json.JSONDecodeError)):
                        body = getattr(exc, "body", "")
                        LOG.error("event rejected by API (%s): %s -> %s", exc, body, self.rejected / path.name)
                        path.with_suffix(".error.txt").write_text(f"{exc}\n{body}\n", encoding="utf-8")
                        for p in (*_files(path), path.with_suffix(".error.txt")):
                            if p.exists():
                                os.replace(p, self.rejected / p.name)
                        continue
                    LOG.warning("event upload failed (%s); %d pending, retry in %.0fs", exc, len(files), self.retry_s)
                    self.stop_event.wait(self.retry_s)
                    return False
            self.uploaded += 1
            for p in _files(path):
                if p.exists():
                    os.replace(p, self.sent / p.name)
            self._trim(self.sent, self.keep_sent)
        return True

    @staticmethod
    def _trim(folder: Path, keep: int) -> None:
        files = list(folder.glob("*.json"))
        if len(files) <= keep:
            return

        def mtime(p: Path) -> float:
            try:
                return p.stat().st_mtime
            except OSError:  # uploaded (and moved) by the other thread meanwhile
                return -1.0

        files = sorted(((mtime(p), p) for p in files), key=lambda t: t[0])
        files = [p for t, p in files if t >= 0]
        for old in files[:max(0, len(files) - keep)]:
            for p in _files(old):
                try:
                    p.unlink()
                except OSError:
                    pass

    def metrics(self) -> dict[str, int]:
        return {"created": self.created, "uploaded": self.uploaded, "failed": self.failed, "skipped": self.skipped,
                "no_image": self.no_image, "pending": len(list(self.pending.glob("*.json"))),
                "rejected": len(list(self.rejected.glob("*.json"))), "realign": dict(self.realign)}

