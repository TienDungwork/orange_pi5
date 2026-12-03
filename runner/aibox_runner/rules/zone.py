"""Zone-dwell rules: intrusion, loitering, vehicle_detect, illegal_parking."""
from __future__ import annotations

from typing import Any, ClassVar, Iterable

from ..protocol import Obj
from .base import VEHICLE_CLASSES, Event, Rule, TrackKey


class DwellRule(Rule):
    """A track whose bbox centre stays inside the polygon (none = whole frame) for `dwell` seconds fires once.

    Brief exits (< exit_grace_s, e.g. detector jitter at the edge) do not reset the timer. Held (Kalman-predicted)
    boxes keep the state but never fire.
    """
    dwell_key: ClassVar[str] = "min_duration_s"
    default_dwell_s: ClassVar[float] = 0.0
    exit_grace_s: ClassVar[float] = 1.0
    red_while_inside: ClassVar[bool] = True  # display: red as soon as inside (else only after the dwell)
    per_object = True

    def __init__(self, rule: dict[str, Any], ctx=None):
        super().__init__(rule, ctx)
        self.dwell_s = max(0.0, self._float(self.dwell_key, self.default_dwell_s))
        self.enter: dict[TrackKey, float] = {}
        self.out_since: dict[TrackKey, float] = {}
        self.first: dict[TrackKey, float] = {}

    def per_track_state(self) -> Iterable[str]:
        return ("enter", "out_since", "first")

    def inside(self, o: Obj, now: float) -> bool:
        return self.in_zone(o)

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        present = {o.key for o in objs}
        for o in objs:
            k = o.key
            if k not in self.first:  # a new track: an ID switch keeps the dwell (loitering: 60 s through a crowd)
                self.first[k] = now
                self.inherit_track(o, now, present, self.enter)
            if o.held:
                continue  # predicted box: keep state (and colour), never fire
            if self.inside(o, now):
                self.enter.setdefault(k, now)
                self.out_since.pop(k, None)
            elif k in self.enter:
                since = self.out_since.setdefault(k, now)
                if now - since > self.exit_grace_s:
                    self.enter.pop(k, None)
                    self.out_since.pop(k, None)
            if k not in self.enter or k in self.out_since:
                self.violating.discard(k)
                continue
            dwell = now - self.enter[k]
            if self.red_while_inside or dwell >= self.dwell_s:
                self.violating.add(k)
            else:
                self.violating.discard(k)
            if dwell >= self.dwell_s and self.can_fire(k, now):
                events.append(self.make_event(ts_ms, o, extra=self.extra(o, dwell)))
        for k in list(self.violating):
            if k not in present:
                self.violating.discard(k)
        return events

    def extra(self, o: Obj, dwell: float) -> dict[str, Any]:
        return {"dwell_s": round(dwell, 1)} if self.dwell_s > 0 else {}


class Intrusion(DwellRule):
    """Only active once a zone is drawn: no polygon means "not set up yet", not "the whole frame is forbidden"."""
    type = "intrusion"
    event_type = "intrusion"
    title = "Xâm nhập vùng cấm"
    severity = "warning"
    default_dwell_s = 1.0
    zone_required = True


class Loitering(DwellRule):
    zone_required = True
    type = "loitering"
    event_type = "loitering"
    title = "Lảng vảng"
    dwell_key = "dwell_s"
    default_dwell_s = 60.0
    exit_grace_s = 5.0
    red_while_inside = False


class VehicleDetect(DwellRule):
    zone_required = True
    type = "vehicle_detect"
    event_type = "vehicle"
    title = "Phát hiện xe trong vùng"
    severity = "info"
    default_classes = VEHICLE_CLASSES

    def extra(self, o: Obj, dwell: float) -> dict[str, Any]:
        return {"vehicle_class": o.cls}


class IllegalParking(DwellRule):
    """Vehicle stationary inside the zone for dwell_s. Moving more than max_move (normalized, centre point)
    restarts the timer. Over minutes a parked vehicle changes track (class flips car <-> truck, occluded by passing
    traffic for longer than the tracker keeps it): a new track appearing where a stationary vehicle was (any vehicle
    class, lost < spot_keep_s ago, or still there) carries over its stationary time — and its "already reported"."""
    zone_required = True
    type = "illegal_parking"
    event_type = "illegal_parking"
    title = "Đỗ xe trái phép"
    default_classes = ("car", "bus", "truck")
    dwell_key = "dwell_s"
    default_dwell_s = 300.0
    exit_grace_s = 3.0
    red_while_inside = False
    spot_keep_s = 60.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.max_move = self._float("max_move", 0.05)
        self.anchor: dict[TrackKey, tuple[float, float]] = {}
        # stationary vehicles whose track ended: (anchor, enter time, fired time or None, last seen)
        self.spots: list[tuple[tuple[float, float], float, float | None, float]] = []

    def per_track_state(self) -> Iterable[str]:
        return ("enter", "out_since", "anchor", "first")

    def on_track_gone(self, key: TrackKey, ts_ms: int) -> list[Event]:
        if key in self.enter and key in self.anchor:
            self.spots.append((self.anchor[key], self.enter[key], self._track_last.get(key), self.seen.get(key, 0.0)))
        return []

    def _inherit(self, o: Obj, c: tuple[float, float], now: float) -> None:
        """A new stationary track takes over the timer of a vehicle that stood right there."""
        near = lambda a: ((c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2) ** 0.5 <= self.max_move  # noqa: E731
        best = None
        for k, a in self.anchor.items():  # a track still alive (other class) or not yet GC'd
            if k != o.key and k in self.enter and near(a) and (best is None or self.enter[k] < best[0]):
                best = (self.enter[k], self._track_last.get(k))
        self.spots = [s for s in self.spots if now - s[3] <= self.spot_keep_s]
        for a, enter, fired, _ in self.spots:
            if near(a) and (best is None or enter < best[0]):
                best = (enter, fired)
        if best is not None:
            self.enter[o.key] = best[0]
            if best[1] is not None:
                self._track_last[o.key] = best[1]

    def inside(self, o: Obj, now: float) -> bool:
        if not self.in_zone(o):
            self.anchor.pop(o.key, None)
            return False
        c = o.anchor
        a = self.anchor.get(o.key)
        if a is None:
            self.anchor[o.key] = c
            self.out_since.pop(o.key, None)
            if o.key not in self.enter:  # not already carried over from a lost track (DwellRule.inherit_track)
                self._inherit(o, c, now)
        elif ((c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2) ** 0.5 > self.max_move:
            self.anchor[o.key] = c
            self.enter.pop(o.key, None)  # moved: restart the stationary timer
            self.out_since.pop(o.key, None)
        return True

    def extra(self, o: Obj, dwell: float) -> dict[str, Any]:
        return {"dwell_s": round(dwell, 1), "vehicle_class": o.cls}
