"""crowd_count, line_cross, staff_absent, fire_smoke."""
from __future__ import annotations

from typing import Any, Iterable

from ..geometry import Point, crossed, line_or_none, points_json, side
from ..protocol import Obj
from .base import ALERT_COLOR, ZONE_COLOR, Event, Rule, TrackKey


class CrowdCount(Rule):
    """Number of (confident, tracked) objects inside the polygon (none = whole frame) > max_count for at least
    sustain_s seconds ("tụ tập": the crowd must persist; legacy key min_duration_s) -> event (rule cooldown)."""
    zone_required = True
    type = "crowd_count"
    event_type = "crowd"
    title = "Vượt số người cho phép"

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.max_count = self._int("max_count", 10)
        key = "sustain_s" if self.cfg.get("sustain_s") not in (None, "") else "min_duration_s"
        self.min_duration_s = max(0.0, self._float(key, 0.0))
        self.count = 0
        self.over_since: float | None = None
        self.under_since: float | None = None

    under_grace_s = 2.5  # a missed detection or two under the threshold does not restart the sustain timer

    def reset(self) -> None:
        super().reset()
        self.count, self.over_since, self.under_since = 0, None, None

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        inside = [o for o in objs if self.in_zone(o)]
        # tracker-predicted (held) boxes are not real detections: during an ID switch the held old box and the new
        # track would both count (false crowds)
        self.count = sum(1 for o in inside if not o.held)
        self.counters.add_sample(self.id, self.camera_id, ts_ms, self.count)
        self.texts = [f"{self.name} · Trong vùng: {self.count}/{self.max_count}"]
        if self.count <= self.max_count:
            self.violating.clear()
            if self.over_since is not None:
                self.under_since = self.under_since if self.under_since is not None else now
                if now - self.under_since >= self.under_grace_s:
                    self.over_since = self.under_since = None
            return []
        self.under_since = None
        self.violating = {o.key for o in inside}
        if self.over_since is None:
            self.over_since = now
        if now - self.over_since < self.min_duration_s or not self.can_fire(None, now):
            return []
        real = [o for o in inside if not o.held]
        best = max(real or inside, key=lambda o: o.conf)
        extra: dict[str, Any] = {"count": self.count, "max_count": self.max_count}
        if self.min_duration_s > 0:
            extra["sustain_s"] = round(now - self.over_since, 1)
        ev = self.make_event(ts_ms, None, extra=extra)
        ev.conf = round(best.conf, 4)
        ev.cls = best.cls
        ev.bbox = _union([o for o in inside])
        ev.label = f"{self.count} người"
        title = "Tụ tập đông người" if self.min_duration_s > 0 else self.title
        ev.title = f"{title} ({self.count}/{self.max_count})"
        return [ev]


def _union(objs: list[Obj]) -> dict[str, float] | None:
    if not objs:
        return None
    x0 = max(0.0, min(o.x for o in objs))
    y0 = max(0.0, min(o.y for o in objs))
    x1 = min(1.0, max(o.x + o.w for o in objs))
    y1 = min(1.0, max(o.y + o.h for o in objs))
    return {"x": x0, "y": y0, "w": max(0.0, x1 - x0), "h": max(0.0, y1 - y0)}


class LineCrosser:
    """Crossings of the A-B segment by the bbox centre, shared by line_cross, vehicle_access and tailgating.

    Anti-jitter without lag. A track is "armed" on a side once its centre is clearly there (>= `hysteresis`, fraction
    of the frame, from the line). A crossing fires as soon as the centre is `trigger_margin` past the line on the other
    side for `settle` consecutive frames, then the track must be clearly on a side again before it can cross again —
    so a person standing on the line with the box centre jittering +-1 % around it is not counted over and over, and
    a track cannot cross back within `rebounce_s`. Held (predicted) boxes never cross."""

    def __init__(self, line: tuple[Point, Point] | None, cfg: dict[str, Any]):
        self.line = line
        self.margin = float(cfg.get("hysteresis", 0.015))
        self.trigger = min(self.margin, float(cfg.get("trigger_margin", 0.006)))
        self.settle = max(1, int(cfg.get("settle_frames", 2)))
        self.rebounce_s = float(cfg.get("rebounce_s", 2.0))
        (ax, ay), (bx, by) = line or ((0.0, 0.0), (1.0, 0.0))
        self._len = max(1e-6, ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5)
        self.armed: dict[TrackKey, tuple[bool, Point]] = {}  # side the track is clearly on (True = right of A->B) + point
        self.pending: dict[TrackKey, int] = {}  # consecutive frames past the line on the other side
        self.crossed_at: dict[TrackKey, float] = {}

    def update(self, o: Obj, now: float) -> str | None:
        """"a_to_b" | "b_to_a" when this frame completes a crossing of track `o`, else None."""
        if not self.line or o.held:
            return None
        k = o.key
        p = o.anchor  # bbox centre
        dist = side(self.line, p) / self._len  # signed distance from the line, frame units
        right = dist > 0
        armed = self.armed.get(k)
        if armed is None or armed[0] == right or abs(dist) < self.trigger:
            self.pending.pop(k, None)
            if abs(dist) >= self.margin:
                self.armed[k] = (right, p)
            return None
        n = self.pending.get(k, 0) + 1
        if n < self.settle:
            self.pending[k] = n
            return None
        self.pending.pop(k, None)
        del self.armed[k]  # must be clearly on a side again before the next crossing
        if abs(dist) >= self.margin:
            self.armed[k] = (right, p)
        d = crossed(self.line, armed[1], p)
        if d is None:
            return None  # changed side outside the segment's extent
        if now - self.crossed_at.get(k, -1e9) < self.rebounce_s:
            return None  # bounced back across right away: not a real crossing
        self.crossed_at[k] = now
        return d

    def forget(self, live: set[TrackKey]) -> None:
        """Drop the state of tracks that are gone (not in `live`)."""
        for st in (self.armed, self.pending, self.crossed_at):
            for k in [k for k in st if k not in live]:
                del st[k]


class LineCross(Rule):
    """The bbox centre crosses the A-B segment. direction: both | a_to_b | b_to_a, where a_to_b = from the left side
    of A->B to its right side as seen on screen (y down): for a line drawn left-to-right, top -> bottom.
    Every crossing is counted in both directions (texts: today since local midnight; per-minute report buckets,
    also per object class: `classes` may list person and/or vehicle classes), independent of `direction` and the
    cooldowns; only events are filtered/rate-limited.

    wrong_way=true (needs direction a_to_b or b_to_a = the ALLOWED direction): only crossings in the opposite
    direction raise an event ("Đi ngược chiều", severity warning, extra.wrong_way=true)."""
    type = "line_cross"
    event_type = "line_cross"
    title = "Vượt line"
    severity = "info"
    default_cooldown_s = 5.0
    flash_s = 2.0
    per_object = True  # every crossing is an event; cooldown_s spaces out notifications

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.line: tuple[Point, Point] | None = line_or_none(self.cfg.get("line"))
        self.direction = str(self.cfg.get("direction") or "both")
        if self.direction not in ("both", "a_to_b", "b_to_a"):
            self.direction = "both"
        self.wrong_way = bool(self.cfg.get("wrong_way", False)) and self.direction != "both"
        self.counts = {"a_to_b": 0, "b_to_a": 0}
        self.class_counts: dict[str, dict[str, int]] = {}
        self.crosser = LineCrosser(self.line, self.cfg)
        self.flash: dict[TrackKey, float] = {}
        self._ts = 0

    def per_track_state(self) -> Iterable[str]:
        return ("flash",)

    def _gc(self, now: float, ts_ms: int) -> list[Event]:
        events = super()._gc(now, ts_ms)
        self.crosser.forget(set(self.seen))
        return events

    def reset(self) -> None:
        super().reset()
        self.crosser.forget(set())

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        if not self.line:
            return events
        for o in objs:
            k = o.key
            d = self.crosser.update(o, now)
            if d is None:
                continue
            self.counts[d] += 1
            cc = self.class_counts.setdefault(o.cls, {"a_to_b": 0, "b_to_a": 0})
            cc[d] += 1
            self.counters.add_cross(self.id, self.camera_id, ts_ms, d, o.cls)  # reports: every crossing, no cooldown
            if self.wrong_way:
                if d == self.direction:
                    continue  # allowed direction: counted only
            elif self.direction != "both" and d != self.direction:
                continue
            self.flash[k] = now
            if self.can_fire(k, now):
                extra = {"direction": d, "count_a_to_b": self.counts["a_to_b"], "count_b_to_a": self.counts["b_to_a"],
                         "object_class": o.cls}
                if self.wrong_way:
                    extra.update(wrong_way=True, allowed_direction=self.direction)
                    ev = self.make_event(ts_ms, o, extra=extra, title="Đi ngược chiều")
                    ev.severity = str(self.cfg.get("severity") or "warning")
                else:
                    ev = self.make_event(ts_ms, o, extra=extra)
                events.append(ev)
        self.violating = {k for k, t in self.flash.items() if now - t <= self.flash_s}
        self._ts = ts_ms
        n_in, n_out = self.counters.today(self.id, ts_ms)
        self.texts = [f"{self.name}: Vào {n_in} · Ra {n_out}"]  # today since local midnight (in = A→B)
        return events

    def shapes(self) -> list[dict[str, Any]]:
        if not self.line:
            return []
        n_in, n_out = self.counters.today(self.id, self._ts) if self._ts else (0, 0)
        return [{"points": points_json(self.line), "label": f"{self.name} ({n_in}/{n_out})",
                 "color": ALERT_COLOR if self.violating else ZONE_COLOR, "rule_id": self.id, "type": self.type}]


class StaffAbsent(Rule):
    """Vắng mặt tại vị trí: fewer than `min_people` (confident, tracked; held boxes count) inside the polygon (none =
    whole frame) for `absent_s` seconds while the schedule is active -> one event per absence episode. The absence
    ends when at least min_people stay for `present_s` (a person just walking through does not end it); then, with
    `report_return`, an info event "returned" carries the absence duration. Schedule start = absence timer start."""
    zone_required = True
    type = "staff_absent"
    event_type = "staff_absent"
    title = "Vắng mặt tại vị trí"
    severity = "warning"

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.min_people = max(1, self._int("min_people", 1))
        self.absent_s = max(1.0, self._float("absent_s", 300.0))
        self.present_s = max(0.0, self._float("present_s", 5.0))
        self.report_return = bool(self.cfg.get("report_return", True))
        self.count = 0
        self.absent_since: float | None = None
        self.present_since: float | None = None
        self.alerted = False

    def reset(self) -> None:
        super().reset()
        self.count, self.absent_since, self.present_since, self.alerted = 0, None, None, False

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        inside = [o for o in objs if self.in_zone(o)]
        self.count = len(inside)
        if self.count >= self.min_people:
            if self.present_since is None:
                self.present_since = now
            if self.absent_since is not None and now - self.present_since >= self.present_s:
                absent = self.present_since - self.absent_since
                if self.alerted and self.report_return:
                    ev = self.make_event(ts_ms, None, title="Đã có người trở lại vị trí", mark=False, extra={
                        "status": "returned", "absent_s": round(absent, 1), "min_people": self.min_people,
                        "count": self.count})
                    ev.severity = "info"
                    ev.bbox = _union([o for o in inside if not o.held] or inside)
                    events.append(ev)
                self.absent_since, self.alerted = None, False
        else:
            self.present_since = None
            if self.absent_since is None:
                self.absent_since = now
            if not self.alerted and now - self.absent_since >= self.absent_s:
                self.alerted = True
                events.append(self.make_event(ts_ms, None, extra={
                    "status": "absent", "absent_s": round(now - self.absent_since, 1), "min_people": self.min_people,
                    "count": self.count}))
        if self.absent_since is not None and self.present_since is None:
            gone = int(now - self.absent_since)
            self.texts = [f"{self.name}: Vắng {gone // 60:02d}:{gone % 60:02d} ({self.count}/{self.min_people})"]
        else:
            self.texts = [f"{self.name}: Có mặt {self.count}/{self.min_people}"]
        return events

    def shapes(self) -> list[dict[str, Any]]:
        if not self.polygon:
            return []
        return [{"points": points_json(self.polygon), "label": self.name,
                 "color": ALERT_COLOR if self.alerted else ZONE_COLOR, "rule_id": self.id, "type": self.type}]


class FireSmoke(Rule):
    """fire/smoke detected (in the optional polygon) on >= min_frames processed frames within window_s seconds.
    The fire/smoke detector runs at a low rate (manifest stage lowfps, ~2-3 fps), so the frames in between carry no
    fire boxes: counting consecutive frames would never reach min_frames. Detections spread over the window are
    counted instead; a gap longer than the window starts over."""
    type = "fire_smoke"
    event_type = "fire_smoke"
    title = "Phát hiện cháy / khói"
    severity = "critical"
    default_classes = ("fire", "smoke")
    default_confidence = 0.4
    default_cooldown_s = 60.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.min_frames = max(1, self._int("min_frames", 3))
        self.window_s = max(1.0, self._float("window_s", 5.0))
        self.hit_ts: list[float] = []
        self.streak = 0

    @classmethod
    def requires_for(cls, cfg: dict[str, Any]) -> list[str]:
        return ["detect:fire", "detect:smoke"]

    def reset(self) -> None:
        super().reset()
        self.hit_ts, self.streak = [], 0

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        hits = [o for o in objs if not o.held and o.conf >= self.confidence and self.in_zone(o)]
        self.hit_ts = [t for t in self.hit_ts if now - t <= self.window_s]
        if hits:
            self.hit_ts.append(now)
        self.streak = len(self.hit_ts)
        self.violating = {o.key for o in objs if self.in_zone(o)} if self.hit_ts else set()
        if not hits or self.streak < self.min_frames or not self.can_fire(None, now):
            return []
        best = max(hits, key=lambda o: (o.cls == "fire", o.conf))
        kinds = sorted({o.cls for o in hits})
        title = "Phát hiện cháy" if "fire" in kinds else "Phát hiện khói"
        return [self.make_event(ts_ms, best, title=title,
                                extra={"kinds": kinds, "frames": self.streak, "count": len(hits),
                                       "window_s": self.window_s})]
