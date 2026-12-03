"""Vehicle functions built on the shared detector + plate reader: vehicle_access (xe ra/vào + biển số),
speed (đo tốc độ), parking_occupancy (bãi đỗ / chỗ trống)."""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ..geometry import Point, in_polygon, line_or_none, points_json
from ..protocol import Attr, Obj
from .base import ALERT_COLOR, VEHICLE_CLASSES, ZONE_COLOR, Event, Rule, TrackKey
from .counting import LineCrosser, _union
from .recognition import PlateRecognition, _iou, format_plate, normalize_plate, plate_is_good

LOG = logging.getLogger("aibox.rules")

DIRECTIONS = ("a_to_b", "b_to_a")


def _hms(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


class VehicleAccess(PlateRecognition):
    """Xe ra/vào: a vehicle whose bbox centre crosses the line is logged with its plate (the PlateRecognition vote of
    its track). `in_direction` (default a_to_b = along the arrow) is "Vào", the other "Ra". The event waits for the
    plate decision (2 identical valid reads, else at track end); a vehicle gone without any read is logged as
    "không đọc được biển". Vehicles inside are kept by plate (entry time; persisted next to the counters spool):
    leaving gives the parking duration, `max_stay_h` > 0 raises one "đỗ quá giờ" event per stay. alert_on: all
    (default: every pass is an event = the access log) | unknown (not on the white list) | blacklist.
    As plate_recognition, the tracks of one vehicle (car <-> truck flips, ID switches) are one vehicle: it crosses
    once. The snapshot is taken at the crossing; the event carries the crossing time; a vehicle lost after crossing
    is logged lost_s later (not at track GC, 10 s)."""
    type = "vehicle_access"
    event_type = "vehicle_access"
    title = "Xe ra/vào"
    severity = "info"
    default_cooldown_s = 0.0
    takes_shots = False  # no best-read shots: one shot at the crossing instead
    flash_s = 2.0
    keep_days = 7
    same_cross_s = 5.0  # another track of the same vehicle crossing the same way within this is the same pass
    VEHICLE_STATE = PlateRecognition.VEHICLE_STATE + ("passes", "crossed")

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.alert_on = str(self.cfg.get("alert_on") or "all")
        self.line: tuple[Point, Point] | None = line_or_none(self.cfg.get("line"))
        self.in_dir = str(self.cfg.get("in_direction") or "a_to_b")
        if self.in_dir not in DIRECTIONS:
            self.in_dir = "a_to_b"
        self.max_stay_s = max(0.0, self._float("max_stay_h", 0.0)) * 3600.0
        self.crosser = LineCrosser(self.line, self.cfg)
        self.passes: dict[TrackKey, tuple[str, int]] = {}  # vehicle crossing waiting for its plate: (dir, ts_ms)
        self.crossed: dict[TrackKey, tuple[str, float]] = {}  # vehicle -> last crossing (dir, s)
        self.flash: dict[TrackKey, float] = {}
        self.inside: dict[str, dict[str, Any]] | None = None  # plate -> {since (ms), cls, alerted}
        self._ts = 0
        self._last_stay_check = 0.0

    def per_track_state(self) -> Iterable[str]:
        return tuple(super().per_track_state()) + ("flash",)

    def active(self, ts_ms: int) -> bool:
        return bool(self.line) and super().active(ts_ms)

    # ------------------------------------------------------------------ vehicles inside (persisted)
    def _state_path(self) -> Path | None:
        spool = getattr(self.counters, "spool", None)
        return Path(spool) / f"vehicle_access_{self.id}.json" if spool else None

    def _load(self) -> None:
        if self.inside is not None:
            return
        self.inside = {}
        p = self._state_path()
        if p and p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                self.inside = {str(k): dict(v) for k, v in (raw.get("inside") or {}).items() if isinstance(v, dict)}
            except (OSError, ValueError):
                LOG.warning("rule %s: unreadable %s (starting empty)", self.id, p)

    def _save(self) -> None:
        p = self._state_path()
        if not p:
            return
        try:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"inside": self.inside}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)
        except OSError:
            LOG.warning("rule %s: cannot write %s", self.id, p)

    # ------------------------------------------------------------------ frames
    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        self._load()
        self._link_tracks(now, objs)
        events: list[Event] = []
        self._ts = ts_ms
        for o in objs:
            r = self.root(o.key)
            if not o.held and self.in_zone(o):
                self.was_in_zone[r] = True
            d = self.crosser.update(o, now)
            if d is not None:
                last = self.crossed.get(r)
                if not (last and last[0] == d and now - last[1] < self.same_cross_s):  # else: its other track
                    self.crossed[r] = (d, now)
                    self.passes[r] = (d, ts_ms)
                    self.shot_wanted.append(r)  # the event image: this moment, not when the plate is decided
                    self.counters.add_cross(self.id, self.camera_id, ts_ms, "a_to_b" if d == self.in_dir else "b_to_a",
                                            o.cls)
                self.flash[o.key] = now
            if r in self.passes:
                events.extend(self._maybe_fire(r, ts_ms, now))
        events.extend(self._decide_lost(ts_ms, now))  # crossed, plate undecided, vehicle lost: decide now
        for r in [r for r in self.passes if not self.votes.get(r)]:  # crossed without any read, lost
            if now - max((self.seen.get(m, -1e18) for m in self._members(r)), default=-1e18) >= self.lost_s:
                events.extend(self._maybe_fire(r, ts_ms, now, gone=True))
        self.violating = {k for k, t in self.flash.items() if now - t <= self.flash_s}
        if self.max_stay_s > 0 and now - self._last_stay_check >= 10:
            self._last_stay_check = now
            events.extend(self._overstays(ts_ms))
        n_in, n_out = self.counters.today(self.id, ts_ms)
        self.texts = [f"{self.name}: Vào {n_in} · Ra {n_out} · Trong bãi {len(self.inside or {})}"]
        return events

    def _gc(self, now: float, ts_ms: int) -> list[Event]:
        events = super()._gc(now, ts_ms)
        self.crosser.forget(set(self.seen))
        return events

    def reset(self) -> None:
        super().reset()
        self.crosser.forget(set())

    def _overstays(self, ts_ms: int) -> list[Event]:
        events, changed = [], False
        for plate, info in list((self.inside or {}).items()):
            stay = (ts_ms - int(info.get("since") or ts_ms)) / 1000.0
            if stay > self.keep_days * 86400:
                del self.inside[plate]  # never seen leaving (missed read / other gate): forget after a week
                changed = True
            elif stay >= self.max_stay_s and not info.get("alerted"):
                info["alerted"] = True
                changed = True
                ev = self.make_event(ts_ms, None, mark=False, title=f"Xe đỗ quá thời gian: {format_plate(plate)}", extra={
                    "plate": plate, "plate_display": format_plate(plate), "stay_s": round(stay), "event": "overstay",
                    "max_stay_h": round(self.max_stay_s / 3600.0, 2), "vehicle_class": info.get("cls")})
                ev.severity = "warning"
                ev.label = format_plate(plate)
                events.append(ev)
        if changed:
            self._save()
        return events

    # ------------------------------------------------------------------ plate decision -> access event
    def _maybe_fire(self, key: TrackKey, ts_ms: int, now: float, *, gone: bool = False) -> list[Event]:
        key = self.root(key)
        p = self.passes.get(key)
        d = self.decided.get(key)
        if p is None or (d is None and not gone):
            return []
        o = self._latest_box(key)
        if o is None:
            return []
        del self.passes[key]
        events = self._access_event(key, o, p[0], p[1], d)  # at the crossing time
        shot = self.shots.pop(key, None)
        for ev in events:
            ev.shot, ev.keys = shot, sorted(self._members(key), key=lambda m: -self.seen.get(m, 0.0))
            ev.image_max_w = self.image_max_w
        if shot and not events:
            self.shot_discard.append(shot)
        return events

    def on_track_gone(self, key: TrackKey, ts_ms: int) -> list[Event]:
        events = super().on_track_gone(key, ts_ms)  # decides from the votes so far -> _maybe_fire(gone=True)
        r = self.root(key)
        now = ts_ms / 1000.0
        alive = any(m != key and now - self.seen.get(m, -1e18) <= self.track_gc_s for m in self._members(r))
        if r in self.passes and not alive:  # crossed, but no plate read at all
            events.extend(self._maybe_fire(r, ts_ms, now, gone=True))
        return events

    def _access_event(self, key: TrackKey, o: Obj, direction: str, ts_ms: int,
                      d: dict[str, Any] | None) -> list[Event]:
        self._load()
        entering = direction == self.in_dir
        plate = (d or {}).get("plate") or ""
        lst = (d or {}).get("list")
        extra: dict[str, Any] = {"event": "in" if entering else "out", "vehicle_class": o.cls,
                                 "plate": plate or None, "plate_display": format_plate(plate) if plate else None,
                                 "list": lst or ("unknown" if plate else None), "owner": (d or {}).get("owner")}
        for k in ("brand", "color", "seat"):
            if d and d.get(k) is not None:
                extra[k] = d[k]
        if plate:
            if entering:
                self.inside[plate] = {"since": ts_ms, "cls": o.cls}
            else:
                info = self.inside.pop(plate, None)
                if info and info.get("since"):
                    extra["stay_s"] = round((ts_ms - int(info["since"])) / 1000.0)
            self._save()
        extra["inside"] = len(self.inside)
        if not self._alerting_pass(lst, plate):
            return []
        word = "vào" if entering else "ra"
        if not plate:
            title, sev = f"Xe {word} (không đọc được biển)", "info"
        elif lst == "black":
            title, sev = f"Xe danh sách đen {word}: {format_plate(plate)}", "critical"
        elif lst != "white" and self.alert_on == "unknown":
            title, sev = f"Xe lạ {word}: {format_plate(plate)}", "warning"
        else:
            title, sev = f"Xe {word}: {format_plate(plate)}", "info"
        if "stay_s" in extra:
            title += f" (đỗ {_hms(extra['stay_s'])})"
        ev = self.make_event(ts_ms, o, title=title, extra=extra, label=format_plate(plate) if plate else None)
        ev.severity = sev if sev == "critical" else str(self.cfg.get("severity") or sev)
        return [ev]

    def _alerting_pass(self, lst: str | None, plate: str) -> bool:
        if lst == "black":
            return True
        if self.alert_on == "blacklist":
            return False
        if self.alert_on == "unknown":
            return lst != "white"  # unread plates are "unknown" too
        return True

    def shapes(self) -> list[dict[str, Any]]:
        if not self.line:
            return []
        n_in, n_out = self.counters.today(self.id, self._ts) if self._ts else (0, 0)
        return [{"points": points_json(self.line), "label": f"{self.name} ({n_in}/{n_out})",
                 "color": ALERT_COLOR if self.violating else ZONE_COLOR, "rule_id": self.id, "type": self.type}]


class SpeedZone(Rule):
    """Đo tốc độ: the polygon is a stretch of road whose real length along the direction of travel is `distance_m`.
    A vehicle's speed = distance it covered / time from entering to leaving the zone (bbox centre, frame times). The
    covered distance is distance_m x the fraction of the zone's extent (along the vehicle's own path) it travelled:
    tracks that cover less than `min_traverse` (default 0.6) of it (entered late, lost in between) are not measured.
    Over `speed_limit_kmh` -> event (one per track). Approximate (perspective, box jitter): about ±10 %.
    read_plate=true also reads the plate (needs the plate models; costs NPU) and puts it in the event."""
    zone_required = True
    type = "speed"
    event_type = "speeding"
    title = "Vượt tốc độ"
    severity = "warning"
    default_classes = VEHICLE_CLASSES
    per_object = True
    default_cooldown_s = 0.0
    default_confidence = 0.4
    exit_grace_s = 0.5
    lost_s = 1.0  # a vehicle lost inside the zone is measured this long after its last box (not at track GC)

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.first: dict[TrackKey, float] = {}
        self.distance_m = max(0.0, self._float("distance_m", 0.0))
        self.limit = max(1.0, self._float("speed_limit_kmh", 30.0))
        self.min_traverse = min(1.0, max(0.2, self._float("min_traverse", 0.6)))
        self.read_plate = bool(self.cfg.get("read_plate", False))
        self.enter: dict[TrackKey, tuple[float, Point]] = {}
        self.last_in: dict[TrackKey, tuple[float, Point]] = {}
        self.done: dict[TrackKey, float] = {}
        self.plates: dict[TrackKey, Counter] = {}
        self.last_speed: float | None = None
        self.count = 0
        self.over = 0

    @classmethod
    def requires_for(cls, cfg: dict[str, Any]) -> list[str]:
        req = Rule.requires_for.__func__(cls, cfg)
        return req + (["plate:detect", "plate:read"] if cfg.get("read_plate") else [])

    def per_track_state(self) -> Iterable[str]:
        return ("enter", "last_in", "done", "plates", "first")

    @property
    def reads_plates(self) -> bool:
        return self.read_plate  # whole frame: the plate is often only readable before / after the measured stretch

    def active(self, ts_ms: int) -> bool:
        return self.distance_m > 0 and super().active(ts_ms)

    def on_attr(self, attr: Attr, ts_ms: int, now: float) -> list[Event]:
        if not self.read_plate or attr.kind != "plate" or not attr.cls:
            return []
        text = normalize_plate(attr.text)
        if 5 <= len(text) <= 10:
            w = (attr.conf if attr.conf is not None else 0.5) * (1.5 if plate_is_good(text) else 1.0)
            self.plates.setdefault((attr.cls, attr.track), Counter())[text] += w
        return []

    def _plate(self, k: TrackKey) -> str | None:
        c = self.plates.get(k)
        if not c:
            return None
        ranked = c.most_common()
        return next((t for t, _ in ranked if plate_is_good(t)), ranked[0][0])

    def speed_of(self, a: tuple[float, Point], b: tuple[float, Point]) -> float | None:
        """km/h between entry a and exit b, None when not measurable."""
        dt = b[0] - a[0]
        vx, vy = b[1][0] - a[1][0], b[1][1] - a[1][1]
        moved = math.hypot(vx, vy)
        if dt < 0.2 or moved < 1e-4 or not self.polygon:
            return None
        ux, uy = vx / moved, vy / moved
        proj = [x * ux + y * uy for x, y in self.polygon]
        extent = max(proj) - min(proj)
        frac = moved / extent if extent > 1e-6 else 0.0
        if frac < self.min_traverse:
            return None
        return self.distance_m * min(1.0, frac) / dt * 3.6

    def _measure(self, k: TrackKey, ts_ms: int, now: float) -> list[Event]:
        a, b = self.enter.get(k), self.last_in.get(k)
        self.enter.pop(k, None)
        self.last_in.pop(k, None)
        if a is None or b is None:
            return []
        v = self.speed_of(a, b)
        if v is None:
            return []
        self.done[k] = now
        self.last_speed = v
        self.count += 1
        self.labels[k] = f"{v:.0f} km/h"
        if v <= self.limit:
            return []
        self.over += 1
        o = self.boxes.get(k)
        if o is None or not self.can_fire(k, now):
            return []
        self.violating.add(k)
        plate = self._plate(k)
        extra = {"speed_kmh": round(v, 1), "limit_kmh": self.limit, "vehicle_class": o.cls,
                 "duration_s": round(b[0] - a[0], 2), "distance_m": self.distance_m}
        if plate:
            extra.update(plate=plate, plate_display=format_plate(plate))
        title = f"Vượt tốc độ: {v:.0f} km/h (giới hạn {self.limit:.0f})" + (f" · {format_plate(plate)}" if plate else "")
        return [self.make_event(ts_ms, o, title=title, extra=extra, label=f"{v:.0f} km/h")]

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        present = {o.key for o in objs}
        for o in objs:
            k = o.key
            if k not in self.first:  # ID switch / class flip mid-zone: keep the entry (else min_traverse fails)
                self.first[k] = now
                prev = self.inherit_track(o, now, present, self.enter)
                if prev is not None:
                    self.last_in.pop(prev, None)
                    if prev in self.plates:
                        self.plates[k] = self.plates.pop(prev)
            if o.held or k in self.done:
                continue
            if self.in_zone(o):
                self.enter.setdefault(k, (now, o.anchor))
                self.last_in[k] = (now, o.anchor)
            elif k in self.enter and now - self.last_in[k][0] > self.exit_grace_s:
                events.extend(self._measure(k, ts_ms, now))
        for k in [k for k in self.enter if k not in present and k in self.last_in and k not in self.done]:
            if now - self.seen.get(k, -1e18) >= self.lost_s:
                events.extend(self._measure(k, ts_ms, now))  # left the frame inside the zone
        self.violating = {k for k in self.violating if k in self.seen}
        last = f" · Gần nhất {self.last_speed:.0f} km/h" if self.last_speed is not None else ""
        self.texts = [f"{self.name}: Giới hạn {self.limit:.0f} km/h · Đo {self.count} xe, vượt {self.over}{last}"]
        return events

    def on_track_gone(self, key: TrackKey, ts_ms: int) -> list[Event]:
        if key in self.enter and key not in self.done:
            return self._measure(key, ts_ms, ts_ms / 1000.0)  # lost while inside (left the frame there)
        return []


class ParkingOccupancy(Rule):
    """Bãi đỗ / chỗ trống: vehicles inside the polygon for at least `min_stay_s` (passing cars do not count; brief
    detection gaps are bridged) are parked. Free = capacity - parked. Parked >= capacity for `sustain_s` -> one "đầy"
    event per full episode; with alert_free, leaving the full state (for sustain_s) raises "có chỗ trống"."""
    zone_required = True
    type = "parking_occupancy"
    event_type = "parking_status"
    title = "Bãi đỗ đã đầy"
    severity = "info"
    default_classes = ("car", "truck", "bus")  # a parked car is sometimes detected as a truck
    default_confidence = 0.4
    default_cooldown_s = 0.0
    exit_grace_s = 5.0
    same_vehicle_iou = 0.6

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.capacity = max(1, self._int("capacity", 10))
        self.min_stay_s = max(0.0, self._float("min_stay_s", 10.0))
        self.sustain_s = max(0.0, self._float("sustain_s", 30.0))
        self.alert_free = bool(self.cfg.get("alert_free", True))
        self.enter: dict[TrackKey, float] = {}
        self.out_since: dict[TrackKey, float] = {}
        self.first: dict[TrackKey, float] = {}
        self.parked = 0
        self.full = False
        self.change_since: float | None = None

    def per_track_state(self) -> Iterable[str]:
        return ("enter", "out_since", "first")

    def reset(self) -> None:
        super().reset()
        self.parked, self.full, self.change_since = 0, False, None

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        parked: list[Obj] = []
        present = {o.key for o in objs}
        for o in objs:
            k = o.key
            if k not in self.first:  # re-tracked parked vehicle: keeps its parking time (any vehicle class)
                self.first[k] = now
                self.inherit_track(o, now, present, self.enter, max_gap_s=self.exit_grace_s, same_family=False)
            if self.in_zone(o):
                self.enter.setdefault(k, now)
                self.out_since.pop(k, None)
            elif k in self.enter:
                if now - self.out_since.setdefault(k, now) > self.exit_grace_s:
                    self.enter.pop(k, None)
                    self.out_since.pop(k, None)
            if k in self.enter and k not in self.out_since and now - self.enter[k] >= self.min_stay_s:
                parked.append(o)
        # one vehicle seen as car and truck at once: count it once
        parked = [o for i, o in enumerate(parked)
                  if not any(p.cls != o.cls and _iou(p, o) >= self.same_vehicle_iou for p in parked[:i])]
        self.parked = len(parked)
        self.counters.add_sample(self.id, self.camera_id, ts_ms, self.parked)
        free = max(0, self.capacity - self.parked)
        now_full = self.parked >= self.capacity
        if now_full != self.full:
            if self.change_since is None:
                self.change_since = now
            if now - self.change_since >= self.sustain_s:
                self.full, self.change_since = now_full, None
                if now_full or self.alert_free:
                    title = (f"Bãi đỗ đã đầy ({self.parked}/{self.capacity})" if now_full
                             else f"Bãi đỗ có chỗ trống ({free}/{self.capacity})")
                    ev = self.make_event(ts_ms, None, title=title, extra={
                        "status": "full" if now_full else "free", "parked": self.parked, "free": free,
                        "capacity": self.capacity})
                    ev.bbox = _union(parked)
                    ev.severity = "warning" if now_full else "info"
                    events.append(ev)
        else:
            self.change_since = None
        self.violating = {o.key for o in parked} if self.full else set()
        self.texts = [f"{self.name}: Đang đỗ {self.parked}/{self.capacity} · Còn trống {free}"]
        return events
