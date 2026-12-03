"""Rule base class: confidence hysteresis, polygon, schedule, cooldowns, per-track state GC, display hints."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar, Iterable

from ..counters import CounterStore
from ..geometry import Point, in_polygon, points_json, polygon_or_none
from ..protocol import Attr, Obj

LOG = logging.getLogger("aibox.rules")

TrackKey = tuple[str, int]

VEHICLE_CLASSES = ("car", "motorbike", "bus", "truck")
ZONE_COLOR = "#f59e0b"
ALERT_COLOR = "#ef4444"


@dataclass
class Event:
    rule_id: Any
    rule_type: str
    event_type: str
    severity: str
    title: str
    camera_id: str
    ts: int                       # epoch ms (engine frame time)
    track: int | None = None
    cls: str | None = None
    conf: float = 0.0
    bbox: dict[str, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    polygon: list[Point] | None = None   # drawn on the snapshot
    line: tuple[Point, Point] | None = None
    label: str | None = None             # bbox label on the snapshot
    notify: bool = False
    crop: bool = False                   # also attach a head/face crop of `bbox` (media label "face_crop")
    # the snapshot: a snap requested earlier (best moment, e.g. the best plate read inside the zone) instead of the
    # newest frame; the bbox is redrawn at the snapped frame from the track history of these tracks
    shot: str | None = None
    keys: list[TrackKey] = field(default_factory=list)
    plate_box: dict[str, float] | None = None  # plate box (frame-normalised) at plate_ts -> drawn + "plate_crop" media
    plate_ts: int | None = None
    image_max_w: int | None = None  # store the overview image at most this wide (high-rate events: plates)


def source_event_id(ev: "Event") -> str:
    """Idempotency key of an event (also referenced by attendance records)."""
    track = ev.track if ev.track is not None else "x"
    return f"r{ev.rule_id}-cam{ev.camera_id}-t{track}-{ev.ts}"


@dataclass
class RuleContext:
    """Shared lookup data from /runtime/config (employees for faces, plates lists)."""
    employees: list[dict[str, Any]] = field(default_factory=list)
    plates: list[dict[str, Any]] = field(default_factory=list)
    _emb_cache: Any = None

    def employee_matrix(self):
        """(N x D unit-norm matrix, [employee per row]) built lazily from employees[].embeddings."""
        if self._emb_cache is None:
            import numpy as np
            rows, owners = [], []
            for emp in self.employees:
                for vec in emp.get("embeddings") or []:
                    try:
                        v = np.asarray(vec, dtype=np.float32).ravel()
                    except (TypeError, ValueError):
                        continue
                    n = float(np.linalg.norm(v))
                    if v.size and n > 0:
                        rows.append(v / n)
                        owners.append(emp)
            dims = {r.size for r in rows}
            if len(dims) > 1:  # mixed models: keep the most common dimension
                common = max(dims, key=lambda d: sum(1 for r in rows if r.size == d))
                keep = [i for i, r in enumerate(rows) if r.size == common]
                rows, owners = [rows[i] for i in keep], [owners[i] for i in keep]
            self._emb_cache = (np.stack(rows) if rows else np.zeros((0, 0), np.float32), owners)
        return self._emb_cache


def parse_hhmm(s: Any) -> int | None:
    try:
        h, m = str(s).strip().split(":")[:2]
        return int(h) * 60 + int(m)
    except (ValueError, AttributeError):
        return None


class Schedule:
    """List of {days:[0..6] (0 = Monday), start:"HH:MM", end:"HH:MM"}; empty = always on.
    end <= start = overnight window (continues into the next day). end "24:00" allowed."""

    def __init__(self, raw: Any):
        self.windows: list[tuple[set[int], int, int]] = []
        for w in raw or []:
            if not isinstance(w, dict):
                continue
            days = {int(d) % 7 for d in (w.get("days") if w.get("days") is not None else range(7))}
            start = parse_hhmm(w.get("start", "00:00"))
            end = parse_hhmm(w.get("end", "24:00"))
            if start is None or end is None:
                continue
            self.windows.append((days, start, end))

    def active(self, when: datetime) -> bool:
        if not self.windows:
            return True
        day, minute = when.weekday(), when.hour * 60 + when.minute
        for days, start, end in self.windows:
            if start < end:
                if day in days and start <= minute < end:
                    return True
            else:  # overnight (or start == end: full day)
                if day in days and minute >= start:
                    return True
                if (day - 1) % 7 in days and minute < end:
                    return True
        return False


class Rule:
    type: ClassVar[str] = ""
    event_type: ClassVar[str] = ""
    title: ClassVar[str] = ""
    severity: ClassVar[str] = "warning"
    default_classes: ClassVar[tuple[str, ...]] = ("person",)
    default_confidence: ClassVar[float] = 0.5
    default_cooldown_s: ClassVar[float] = 30.0
    track_gc_s: ClassVar[float] = 10.0
    hold_confirm_s: ClassVar[float] = 2.0  # a track that reached `confidence` stays a candidate while tracked
    # zone functions (vùng cấm, đếm người, xe trong vùng...): no polygon = "not set up yet", the rule stays idle
    # (no events, no red boxes) until a zone is drawn — never "the whole frame"
    zone_required: ClassVar[bool] = False
    # "theo camera" (no fps set) processes every source frame up to this rate; None = the runner's AUTO_FPS_MAX (25).
    # Face / plate functions: 15 (16 FullHD cameras at 20 fps drop 13-24 % of the crops, at 15 fps < 3 %)
    auto_fps_max: ClassVar[float | None] = None
    # one event per object (a person / vehicle): every object's event is recorded, cooldown_s only spaces out the
    # notifications (Telegram) — a rule-wide cooldown used to DROP the events of other objects passing meanwhile
    # (a line crossing is a one-frame event; a vehicle that left the zone never retried). Scene rules (crowd, fire,
    # staff absent, parking full) keep the rule-wide cooldown.
    per_object: ClassVar[bool] = False

    def __init__(self, rule: dict[str, Any], ctx: RuleContext | None = None):
        self.id = rule.get("id")
        self.camera_id = str(rule.get("camera_id"))
        cfg = rule.get("config") if isinstance(rule.get("config"), dict) else {}
        self.cfg: dict[str, Any] = cfg
        self.ctx = ctx or RuleContext()
        self.name = str(rule.get("name") or cfg.get("name") or self.title)
        # the API sends the catalog event_type with every rule; the class default is the fallback
        self.event_type = str(rule.get("event_type") or type(self).event_type)
        self.confidence = self._float("confidence", self.default_confidence)
        self.cooldown_s = self._float("cooldown_s", self.default_cooldown_s)
        # one event per (rule, track) within this window (production zone-guard: 300 s)
        self.track_cooldown_s = self._float("track_cooldown_s", max(self.cooldown_s, 300.0))
        self.schedule = Schedule(cfg.get("schedule"))
        self.polygon = polygon_or_none(cfg.get("polygon"))
        # point tested against the zone: "center" (product default: the bbox centre) | "foot" (ground point: zones
        # drawn on the floor / road)
        self.point_mode = "foot" if str(cfg.get("anchor") or "") == "foot" else "center"
        classes = cfg.get("classes")
        self.classes: set[str] = {str(c) for c in classes} if isinstance(classes, list) and classes else set(self.default_classes)
        self.fps = self._float("fps", 10.0)
        self.notify = bool(cfg.get("notify", False))
        self.severity = str(cfg.get("severity") or type(self).severity)
        self.violating: set[TrackKey] = set()
        self.labels: dict[TrackKey, str] = {}
        self.texts: list[str] = []
        self._rule_last: float | None = None
        self._notify_last: float | None = None
        self._track_last: dict[TrackKey, float] = {}
        self._confirmed: dict[TrackKey, float] = {}
        self.seen: dict[TrackKey, float] = {}
        self.boxes: dict[TrackKey, Obj] = {}
        self._was_active = True
        # per-minute report counters (§8.2); the runner replaces this private store with its shared, spooled one
        self.counters: CounterStore = CounterStore()

    # ------------------------------------------------------------------ config helpers
    def _float(self, key: str, default: float) -> float:
        try:
            v = self.cfg.get(key)
            return default if v is None or v == "" else float(v)
        except (TypeError, ValueError):
            return default

    def _int(self, key: str, default: int) -> int:
        return int(round(self._float(key, float(default))))

    @classmethod
    def requires_for(cls, cfg: dict[str, Any]) -> list[str]:
        classes = cfg.get("classes") if isinstance(cfg.get("classes"), list) and cfg.get("classes") else cls.default_classes
        return [f"detect:{c}" for c in classes]

    def requires(self) -> list[str]:
        return self.requires_for(self.cfg)

    def set_context(self, ctx: RuleContext) -> None:
        """New employees/plates from a config refresh; track state is kept."""
        self.ctx = ctx

    # ------------------------------------------------------------------ public entry points
    def active(self, ts_ms: int) -> bool:
        if self.zone_required and not self.polygon:
            return False
        return self.schedule.active(datetime.fromtimestamp(ts_ms / 1000.0))

    def process(self, ts_ms: int, objs: list[Obj]) -> list[Event]:
        now = ts_ms / 1000.0
        if not self.active(ts_ms):
            if self._was_active:
                self.reset()
            self._was_active = False
            return []
        self._was_active = True
        cands = self.candidates(now, objs)
        events = self.on_frame(ts_ms, now, cands)
        events.extend(self._gc(now, ts_ms))
        return events

    def attr(self, attr: Attr, ts_ms: int) -> list[Event]:
        if not self.active(ts_ms):
            return []
        return self.on_attr(attr, ts_ms, ts_ms / 1000.0)

    # ------------------------------------------------------------------ to override
    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        raise NotImplementedError

    def on_attr(self, attr: Attr, ts_ms: int, now: float) -> list[Event]:
        return []

    def reset(self) -> None:
        """Schedule went inactive: forget dwell/vote state (cooldowns kept)."""
        self.violating.clear()
        self.texts = []
        for name in self.per_track_state():
            getattr(self, name).clear()

    def per_track_state(self) -> Iterable[str]:
        """Names of dict attributes keyed by TrackKey to garbage-collect with the track."""
        return ()

    def on_track_gone(self, key: TrackKey, ts_ms: int) -> list[Event]:
        return []

    # ------------------------------------------------------------------ helpers
    def candidates(self, now: float, objs: list[Obj]) -> list[Obj]:
        out = []
        for o in objs:
            if o.cls not in self.classes:
                continue
            k = o.key
            if o.conf >= self.confidence:
                self._confirmed[k] = now
            elif now - self._confirmed.get(k, -1e18) > self.hold_confirm_s:
                continue
            else:
                self._confirmed[k] = now
            self.seen[k] = now
            self.boxes[k] = o
            out.append(o)
        return out

    def in_zone(self, o: Obj) -> bool:
        return in_polygon(o.ground if self.point_mode == "foot" else o.anchor, self.polygon)

    def inherit_track(self, o: Obj, now: float, present: set[TrackKey], times: dict[TrackKey, Any],
                      *, max_gap_s: float = 1.5, same_family: bool = True) -> TrackKey | None:
        """A new track that continues one lost moments ago right there (ID switch, class flip) takes over its entry
        time in `times` (popped from the old track, so a wait / dwell is not split in two) and its "already
        reported" state. Returns the predecessor."""
        prev = self.predecessor(o, now, present, max_gap_s=max_gap_s, same_family=same_family)
        if prev is None or prev not in times:
            return None
        times[o.key] = times.pop(prev)
        if prev in self._track_last:
            self._track_last[o.key] = self._track_last[prev]
        return prev

    @property
    def reads_plates(self) -> bool:
        """The rule consumes plate reads (engine crop models on its vehicle classes)."""
        return False

    def plate_tracks(self, objs: list[Obj]) -> set[TrackKey] | None:
        """Tracks whose plate this rule still needs read (engine crop_only); None = every track of its classes."""
        return None

    def _gc(self, now: float, ts_ms: int) -> list[Event]:
        events: list[Event] = []
        stale = [k for k, t in self.seen.items() if now - t > self.track_gc_s]
        for k in stale:
            events.extend(self.on_track_gone(k, ts_ms) or [])
            self.seen.pop(k, None)
            self.boxes.pop(k, None)
            self._confirmed.pop(k, None)
            self.violating.discard(k)
            self.labels.pop(k, None)
            for name in self.per_track_state():
                getattr(self, name).pop(k, None)
        for k in [k for k, t in self._track_last.items() if now - t > self.track_cooldown_s]:
            del self._track_last[k]
        return events

    def can_fire(self, key: TrackKey | None, now: float) -> bool:
        rule_wide = not self.per_object or key is None
        if rule_wide and self._rule_last is not None and now - self._rule_last < self.cooldown_s:
            return False
        if key is not None and now - self._track_last.get(key, -1e18) < self.track_cooldown_s:
            return False
        return True

    def track_fired(self, key: TrackKey) -> bool:
        return key in self._track_last

    def urgent(self, ev: Event) -> Event:
        """Critical events (blacklist, fall) are always notified, whatever the notification spacing."""
        ev.notify = self.notify
        return ev

    def predecessor(self, o: Obj, now: float, present: set[TrackKey], *, max_gap_s: float = 1.5, dist: float = 0.5,
                    same_family: bool = True) -> TrackKey | None:
        """A track lost moments ago (not in this frame, last box within max_gap_s) right where `o` appears: the
        tracker lost the object and re-found it under a new id (occlusion, a fall changing the box shape) or the
        detector changed its class (car <-> truck). Rules carry their timers over to the new id."""
        moto = o.cls == "motorbike"
        best, best_d = None, 1e9
        for k, t in self.seen.items():
            if k == o.key or k in present or now - t > max_gap_s:
                continue
            if same_family and (k[0] == "motorbike") != moto:
                continue
            if (k[0] == "person") != (o.cls == "person"):
                continue
            p = self.boxes.get(k)
            if p is None:
                continue
            (ax, ay), (bx, by) = o.anchor, p.anchor
            d = math.hypot(ax - bx, ay - by)
            if d <= dist * max(p.w, p.h, o.w, o.h) and d < best_d:
                best, best_d = k, d
        return best

    def make_event(self, ts_ms: int, obj: Obj | None, *, extra: dict[str, Any] | None = None,
                   title: str | None = None, label: str | None = None, mark: bool = True) -> Event:
        now = ts_ms / 1000.0
        notify = self.notify
        if mark:
            if self.per_object and notify:  # per-object rules: the cooldown spaces out notifications only
                if self._notify_last is not None and now - self._notify_last < self.cooldown_s:
                    notify = False
                else:
                    self._notify_last = now
            self._rule_last = now
            if obj is not None:
                self._track_last[obj.key] = now
        return Event(
            rule_id=self.id, rule_type=self.type, event_type=self.event_type, severity=self.severity,
            title=title or self.title, camera_id=self.camera_id, ts=ts_ms,
            track=obj.track if obj else None, cls=obj.cls if obj else None,
            conf=round(float(obj.conf), 4) if obj else 0.0, bbox=obj.bbox() if obj else None,
            extra=dict(extra or {}), polygon=self.polygon, line=getattr(self, "line", None),
            label=label or (self.labels.get(obj.key) if obj else None) or (f"{obj.cls} {obj.track}" if obj else None),
            notify=notify,
        )

    def shapes(self) -> list[dict[str, Any]]:
        """Zones/lines for the LiveView overlay."""
        if self.polygon:
            return [{"points": points_json(self.polygon), "label": self.name,
                     "color": ALERT_COLOR if self.violating else ZONE_COLOR, "rule_id": self.id, "type": self.type}]
        return []
