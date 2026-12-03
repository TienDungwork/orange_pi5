"""Face attendance (điểm danh) records: first seen = check-in, last seen = check-out, per employee per local day.

Rules (`face_attendance`) call `sight()` / `touch()` from the engine reader thread; the runner calls `flush()` every
few seconds. A record is CUMULATIVE for (employee, day): `first_seen` / `last_seen` (ISO), the camera of each, the
source_event_id of the check-in event (its snapshot becomes the record's photo) and the number of recognitions per
camera. The API merges idempotently (min first_seen, max last_seen, max count per camera), so a record can be
resent any number of times: the whole state is persisted to `<spool>/state.json` and every changed record stays
"dirty" until the API accepted it (API down / runner restart = sent later, never lost or double counted).

POST /api/v1/runtime/attendance {"items":[{employee_id, date: "YYYY-MM-DD" (box local day), first_seen, last_seen,
first_camera_id, last_camera_id, first_event_id, counts: {"<camera_id>": n}, rule_id}]}
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

LOG = logging.getLogger("aibox.attendance")

MODES = ("check_in", "check_out", "both")


def local_day(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d")


def iso_utc(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _num(v: Any) -> Any:
    s = str(v)
    return int(s) if s.lstrip("-").isdigit() else v


class AttendanceStore:
    def __init__(self, spool_dir: str | Path | None = None, *, send: Callable[[list[dict[str, Any]]], Any] | None = None,
                 keep_days: int = 3):
        self.send = send
        self.keep_days = keep_days
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self.records: dict[str, dict[str, Any]] = {}   # "<employee_id>|<day>" -> record
        self.dirty: set[str] = set()
        self.uploaded = self.failed = 0
        self.spool = Path(spool_dir) if spool_dir else None
        if self.spool:
            self.spool.mkdir(parents=True, exist_ok=True)
            try:
                raw = json.loads((self.spool / "state.json").read_text(encoding="utf-8"))
                self.records = {str(k): v for k, v in (raw.get("records") or {}).items() if isinstance(v, dict)}
                self.dirty = {str(k) for k in raw.get("dirty") or [] if str(k) in self.records}
            except (OSError, ValueError, AttributeError):
                pass

    # ------------------------------------------------------------------ intake (engine reader thread)
    def _rec(self, employee_id: Any, day: str) -> tuple[str, dict[str, Any]]:
        key = f"{employee_id}|{day}"
        rec = self.records.get(key)
        if rec is None:
            rec = self.records[key] = {"employee_id": _num(employee_id), "date": day, "first_seen": None,
                                       "last_seen": None, "first_camera_id": None, "last_camera_id": None,
                                       "first_event_id": None, "counts": {}, "rule_id": None}
        return key, rec

    def sight(self, employee_id: Any, camera_id: Any, ts_ms: int, mode: str = "both", *, rule_id: Any = None,
              new_track: bool = True) -> bool:
        """A recognised employee on a camera. Returns True when this sighting is the employee's first check-in of
        the (local) day as known to this runner (the caller may then emit a check-in event)."""
        mode = mode if mode in MODES else "both"
        with self._lock:
            key, rec = self._rec(employee_id, local_day(ts_ms))
            first = False
            if mode in ("check_in", "both") and (rec["first_seen"] is None or ts_ms < rec["first_seen"]):
                first = rec["first_seen"] is None
                rec["first_seen"], rec["first_camera_id"] = int(ts_ms), _num(camera_id)
            if mode in ("check_out", "both") and (rec["last_seen"] is None or ts_ms > rec["last_seen"]):
                rec["last_seen"], rec["last_camera_id"] = int(ts_ms), _num(camera_id)
            if new_track:
                cam = str(camera_id)
                rec["counts"][cam] = int(rec["counts"].get(cam, 0)) + 1
            if rule_id is not None:
                rec["rule_id"] = _num(rule_id)
            self.dirty.add(key)
            return first

    def touch(self, employee_id: Any, camera_id: Any, ts_ms: int, mode: str = "both") -> None:
        """Still visible: move the check-out time (no new recognition counted)."""
        if mode in ("check_out", "both"):
            self.sight(employee_id, camera_id, ts_ms, "check_out", new_track=False)

    def set_first_event(self, employee_id: Any, ts_ms: int, source_event_id: str) -> None:
        with self._lock:
            key, rec = self._rec(employee_id, local_day(ts_ms))
            if rec["first_seen"] == int(ts_ms) or rec["first_event_id"] is None:
                rec["first_event_id"] = source_event_id
                self.dirty.add(key)

    def checked_in(self, employee_id: Any, ts_ms: int) -> bool:
        with self._lock:
            rec = self.records.get(f"{employee_id}|{local_day(ts_ms)}")
            return bool(rec and rec["first_seen"] is not None)

    # ------------------------------------------------------------------ flush
    @staticmethod
    def _item(rec: dict[str, Any]) -> dict[str, Any]:
        return {**rec, "first_seen": iso_utc(rec["first_seen"]), "last_seen": iso_utc(rec["last_seen"]),
                "counts": dict(rec["counts"])}

    def _gc(self, now: datetime) -> None:
        cut = (now - timedelta(days=self.keep_days)).strftime("%Y-%m-%d")
        for key in [k for k, r in self.records.items() if r["date"] < cut and k not in self.dirty]:
            del self.records[key]

    def _save(self) -> None:
        if not self.spool:
            return
        with self._lock:
            data = json.dumps({"records": self.records, "dirty": sorted(self.dirty)}, ensure_ascii=False)
        try:
            tmp = self.spool / ".state.json.tmp"
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, self.spool / "state.json")
        except OSError as exc:
            LOG.error("attendance state not saved: %s", exc)

    def flush(self, now: datetime | None = None) -> bool:
        """Send every dirty record. Returns True when nothing is left to send."""
        with self._flush_lock:
            with self._lock:
                self._gc(now or datetime.now())
                keys = sorted(self.dirty)
                items = [self._item(self.records[k]) for k in keys]
                snapshot = {k: json.dumps(self.records[k], sort_keys=True) for k in keys}
            ok = True
            if items and self.send is not None:
                try:
                    for i in range(0, len(items), 500):
                        self.send(items[i:i + 500])
                    self.uploaded += len(items)
                    with self._lock:  # a record changed while sending stays dirty
                        for k in keys:
                            if json.dumps(self.records.get(k), sort_keys=True) == snapshot[k]:
                                self.dirty.discard(k)
                except Exception as exc:
                    self.failed += 1
                    ok = False
                    if getattr(exc, "retryable", True):
                        LOG.warning("attendance upload failed (%s); %d record(s) kept", exc, len(items))
                    else:  # the API rejects this payload: resending it cannot succeed
                        LOG.error("attendance rejected by API (%s): %s", exc, getattr(exc, "body", ""))
                        with self._lock:
                            self.dirty.difference_update(keys)
            elif items:
                ok = False
            self._save()
            return ok and not self.dirty

    def metrics(self) -> dict[str, int]:
        with self._lock:
            return {"records": len(self.records), "dirty": len(self.dirty), "uploaded": self.uploaded,
                    "failed": self.failed}
