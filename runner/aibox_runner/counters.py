"""Per-minute counters for reports (ARCHITECTURE §8.2): line_cross in/out, crowd_count max/avg per (rule, minute).
line_cross also counts per object class (person, car, motorbike, ...): item `by_class: {cls: {in, out}}`.

Rules call `add_cross` / `add_sample` from the engine reader thread; the runner calls `flush()` every 60 s. Completed
minute buckets are taken OUT of memory, written to `<spool>/pending/*.json` (atomic) and then POSTed oldest-first to
`/api/v1/runtime/counters`. The API upserts by (rule_id, bucket_start) ADDING counts, so every delta must be sent
exactly once: a bucket lives either in memory or in exactly one spool file, and a file moves to `sent/` right after
the API accepted it (4xx -> `rejected/`). A frame that arrives late for an already flushed minute just creates a
new small delta for that minute. Pending files older than 7 days are dropped.

Also keeps "today" line totals per rule (local midnight reset, persisted in `today.json`) for the LiveView texts.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

LOG = logging.getLogger("aibox.counters")

BUCKET_MS = 60_000
MAX_AGE_S = 7 * 86400


def bucket_of(ts_ms: int) -> int:
    return int(ts_ms) // BUCKET_MS * BUCKET_MS


def iso_minute(bucket_ms: int) -> str:
    return datetime.fromtimestamp(bucket_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_day(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d")


@dataclass
class Bucket:
    camera_id: str
    in_count: int = 0
    out_count: int = 0
    max_count: int = 0
    sum_count: float = 0.0
    samples: int = 0
    classes: dict[str, list[int]] = field(default_factory=dict)  # cls -> [in, out]
    heat: dict[str, dict[int, float]] = field(default_factory=dict)  # heatmap: cls -> {cell index: seconds}
    grid: tuple[int, int] = (0, 0)  # heatmap grid (w, h); cell index = row * w + col

    def merge(self, o: "Bucket") -> None:
        self.in_count += o.in_count
        self.out_count += o.out_count
        self.max_count = max(self.max_count, o.max_count)
        self.sum_count += o.sum_count
        self.samples += o.samples
        for cls, (i, out) in o.classes.items():
            c = self.classes.setdefault(cls, [0, 0])
            c[0] += i
            c[1] += out
        if o.heat:
            self.grid = o.grid
            for cls, cells in o.heat.items():
                h = self.heat.setdefault(cls, {})
                for idx, v in cells.items():
                    h[idx] = h.get(idx, 0.0) + v


def _rule_key(rule_id: Any) -> Any:
    s = str(rule_id)
    return int(s) if s.isdigit() else rule_id


class CounterStore:
    def __init__(self, spool_dir: str | Path | None = None, *, send: Callable[[list[dict[str, Any]]], Any] | None = None,
                 grace_s: float = 5.0, keep_sent: int = 200, max_age_s: float = MAX_AGE_S):
        self.send = send
        self.grace_ms = int(grace_s * 1000)
        self.keep_sent = keep_sent
        self.max_age_s = max_age_s
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._buckets: dict[tuple[str, int], Bucket] = {}
        self._today: dict[str, list] = {}  # rule_id -> [local day, in, out]
        self._seq = 0
        self.spool = Path(spool_dir) if spool_dir else None
        self.uploaded = self.failed = self.dropped = 0
        if self.spool:
            self.pending, self.sent, self.rejected = self.spool / "pending", self.spool / "sent", self.spool / "rejected"
            for d in (self.pending, self.sent, self.rejected):
                d.mkdir(parents=True, exist_ok=True)
            try:
                raw = json.loads((self.spool / "today.json").read_text(encoding="utf-8"))
                self._today = {str(k): list(v) for k, v in raw.items() if isinstance(v, list) and len(v) == 3}
            except (OSError, ValueError, AttributeError):
                pass

    # ------------------------------------------------------------------ intake (engine reader thread)
    def _bucket(self, rule_id: Any, camera_id: Any, ts_ms: int) -> Bucket:
        key = (str(rule_id), bucket_of(ts_ms))
        b = self._buckets.get(key)
        if b is None:
            b = self._buckets[key] = Bucket(camera_id=str(camera_id))
        return b

    def add_cross(self, rule_id: Any, camera_id: Any, ts_ms: int, direction: str, cls: str | None = None) -> None:
        """direction a_to_b = in, b_to_a = out; `cls` (object class) feeds the per-class counts."""
        inbound = direction == "a_to_b"
        with self._lock:
            b = self._bucket(rule_id, camera_id, ts_ms)
            if inbound:
                b.in_count += 1
            else:
                b.out_count += 1
            if cls:
                b.classes.setdefault(str(cls), [0, 0])[0 if inbound else 1] += 1
            day = local_day(ts_ms)
            t = self._today.get(str(rule_id))
            if t is None or t[0] != day:
                t = self._today[str(rule_id)] = [day, 0, 0]
            t[1 if inbound else 2] += 1

    def add_sample(self, rule_id: Any, camera_id: Any, ts_ms: int, count: int) -> None:
        with self._lock:
            b = self._bucket(rule_id, camera_id, ts_ms)
            b.max_count = max(b.max_count, int(count))
            b.sum_count += count
            b.samples += 1

    def add_heat(self, rule_id: Any, camera_id: Any, ts_ms: int, grid: tuple[int, int],
                 cells: dict[str, dict[int, float]]) -> None:
        """Heatmap presence of one frame: per class {cell index: seconds} on a grid (w, h)."""
        with self._lock:
            b = self._bucket(rule_id, camera_id, ts_ms)
            b.grid = grid
            for cls, add in cells.items():
                h = b.heat.setdefault(cls, {})
                for idx, v in add.items():
                    h[idx] = h.get(idx, 0.0) + v

    def today(self, rule_id: Any, ts_ms: int) -> tuple[int, int]:
        """(in, out) since local midnight of ts_ms."""
        with self._lock:
            t = self._today.get(str(rule_id))
            if t is None or t[0] != local_day(ts_ms):
                return 0, 0
            return int(t[1]), int(t[2])

    # ------------------------------------------------------------------ flush (counter thread)
    def take(self, now_ms: int | None = None, include_partial: bool = False) -> list[dict[str, Any]]:
        """Remove and return completed buckets (all buckets when include_partial) as API items."""
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        with self._lock:
            keys = [k for k in self._buckets
                    if include_partial or k[1] + BUCKET_MS + self.grace_ms <= now_ms]
            taken = [(k, self._buckets.pop(k)) for k in sorted(keys, key=lambda k: (k[1], k[0]))]
        return [self._item(k, b) for k, b in taken]

    @staticmethod
    def _item(key: tuple[str, int], b: Bucket) -> dict[str, Any]:
        item = {"rule_id": _rule_key(key[0]), "camera_id": _rule_key(b.camera_id), "bucket_start": iso_minute(key[1]),
                "in_count": b.in_count, "out_count": b.out_count, "max_count": b.max_count,
                "avg_count": round(b.sum_count / b.samples, 3) if b.samples else 0.0, "samples": b.samples}
        if b.classes:
            item["by_class"] = {c: {"in": v[0], "out": v[1]} for c, v in sorted(b.classes.items())}
        if b.heat:
            item["heat"] = {"grid": list(b.grid), "cells": {
                c: {str(i): round(v, 2) for i, v in sorted(cells.items()) if v >= 0.005} for c, cells in sorted(b.heat.items())}}
        return item

    def _restore(self, items: list[dict[str, Any]]) -> None:
        """Put items back into memory (spool write failed) so they go out with the next flush."""
        with self._lock:
            for it in items:
                ts = int(datetime.strptime(it["bucket_start"], "%Y-%m-%dT%H:%M:%SZ")
                         .replace(tzinfo=timezone.utc).timestamp() * 1000)
                b = Bucket(camera_id=str(it["camera_id"]), in_count=it["in_count"], out_count=it["out_count"],
                           max_count=it["max_count"], sum_count=it["avg_count"] * it["samples"],
                           samples=it["samples"],
                           classes={c: [int(v.get("in", 0)), int(v.get("out", 0))]
                                    for c, v in (it.get("by_class") or {}).items()})
                heat = it.get("heat") or {}
                if heat.get("cells"):
                    b.grid = tuple(heat.get("grid") or (0, 0))
                    b.heat = {c: {int(i): float(v) for i, v in cells.items()} for c, cells in heat["cells"].items()}
                self._bucket(it["rule_id"], it["camera_id"], ts).merge(b)

    def flush(self, now_ms: int | None = None, include_partial: bool = False) -> bool:
        """Spool completed buckets and upload everything pending. Returns True when nothing is left pending."""
        with self._flush_lock:
            items = self.take(now_ms, include_partial)
            if self.spool is None:
                if items and self.send is not None:
                    try:
                        self.send(items)
                        self.uploaded += len(items)
                    except Exception as exc:
                        LOG.warning("counter upload failed (%s); kept in memory", exc)
                        self._restore(items)
                        return False
                return True
            if items:
                try:
                    self._write(items)
                except OSError as exc:
                    LOG.error("counter spool write failed (%s); kept in memory", exc)
                    self._restore(items)
            self._save_today()
            return self.upload_pending()

    def _write(self, items: list[dict[str, Any]]) -> Path:
        self._seq += 1
        created = time.time()
        name = f"{int(created * 1000):013d}-{os.getpid()}-{self._seq:06d}.json"
        tmp = self.pending / f".{name}.tmp"
        tmp.write_text(json.dumps({"created": created, "items": items}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.pending / name)
        return self.pending / name

    def _save_today(self) -> None:
        with self._lock:
            data = json.dumps(self._today)
        try:
            tmp = self.spool / ".today.json.tmp"
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, self.spool / "today.json")
        except OSError:
            pass

    def upload_pending(self) -> bool:
        if self.spool is None:
            return True
        files = sorted(self.pending.glob("*.json"))  # name = creation ms: oldest first
        now = time.time()
        for path in files:
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                created = float(doc.get("created") or path.stat().st_mtime)
                items = doc["items"]
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                LOG.error("bad counter spool file %s (%s) -> rejected", path.name, exc)
                self._move(path, self.rejected)
                continue
            if now - created > self.max_age_s:
                LOG.warning("dropping counter spool %s (older than %.0f days)", path.name, self.max_age_s / 86400)
                self.dropped += len(items)
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
            if self.send is None:
                return False
            try:
                self.send(items)
            except Exception as exc:
                self.failed += 1
                if getattr(exc, "retryable", True):
                    LOG.warning("counter upload failed (%s); %d file(s) pending", exc, len(files))
                    return False
                LOG.error("counters rejected by API (%s): %s -> rejected/", exc, getattr(exc, "body", ""))
                self._move(path, self.rejected)
                continue
            self.uploaded += len(items)
            self._move(path, self.sent)  # mark sent: never resent
            self._trim()
        return True

    @staticmethod
    def _move(path: Path, folder: Path) -> None:
        try:
            os.replace(path, folder / path.name)
        except OSError:
            try:
                path.unlink()
            except OSError:
                LOG.error("cannot move/remove counter spool %s: may be resent", path)

    def _trim(self) -> None:
        files = sorted(self.sent.glob("*.json"))
        for old in files[:max(0, len(files) - self.keep_sent)]:
            try:
                old.unlink()
            except OSError:
                pass

    def metrics(self) -> dict[str, int]:
        with self._lock:
            mem = len(self._buckets)
        pending = len(list(self.pending.glob("*.json"))) if self.spool else 0
        return {"buckets": mem, "pending_files": pending, "uploaded": self.uploaded, "failed": self.failed,
                "dropped": self.dropped}
