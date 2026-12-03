"""People functions built on the person detector (+ faces): queue (hàng chờ), person_down (người ngã / nằm),
tailgating (đi theo đuôi qua cửa)."""
from __future__ import annotations

from typing import Any, Iterable

from ..geometry import Point, line_or_none, points_json
from ..protocol import Obj
from .base import ALERT_COLOR, ZONE_COLOR, Event, Rule, TrackKey
from .counting import LineCrosser, _union
from .recognition import FaceVoting


def _mmss(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 60:02d}:{s % 60:02d}"


class QueueMonitor(Rule):
    """Hàng chờ: people (bbox centre) in the queue polygon. Each person's wait = time since entering (brief exits
    bridged). More than `max_people` for `sustain_s` -> "hàng chờ quá dài" (rule cooldown); a person waiting longer
    than `max_wait_s` (0 = off) -> "chờ quá lâu" (once per person). Finished waits feed the average shown live and
    sent in the events."""
    zone_required = True
    type = "queue"
    event_type = "queue"
    title = "Hàng chờ quá dài"
    severity = "warning"
    default_cooldown_s = 300.0
    exit_grace_s = 3.0
    min_wait_s = 5.0   # shorter stays (walking through the zone) are not waits

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.max_people = max(1, self._int("max_people", 5))
        self.max_wait_s = max(0.0, self._float("max_wait_s", 300.0))
        self.sustain_s = max(0.0, self._float("sustain_s", 30.0))
        self.enter: dict[TrackKey, float] = {}
        self.out_since: dict[TrackKey, float] = {}
        self.waits: list[float] = []  # finished waits, newest last (last 50)
        self.over_since: float | None = None
        self.under_since: float | None = None
        self.count = 0
        self.first: dict[TrackKey, float] = {}

    under_grace_s = 2.5

    def per_track_state(self) -> Iterable[str]:
        return ("enter", "out_since", "first")

    def reset(self) -> None:
        super().reset()
        self.over_since, self.under_since, self.count = None, None, 0

    def _finish(self, k: TrackKey, end: float) -> None:
        start = self.enter.pop(k, None)
        self.out_since.pop(k, None)
        if start is not None and end - start >= self.min_wait_s:
            self.waits.append(end - start)
            del self.waits[:-50]

    def avg_wait(self) -> float | None:
        return sum(self.waits) / len(self.waits) if self.waits else None

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        inside: list[Obj] = []
        present = {o.key for o in objs}
        for o in objs:
            k = o.key
            if k not in self.first:  # ID switch in the queue: the person keeps waiting (one wait, not two pieces)
                self.first[k] = now
                if self.inherit_track(o, now, present, self.enter):
                    self.out_since.pop(k, None)
            if self.in_zone(o):
                self.enter.setdefault(k, now)
                self.out_since.pop(k, None)
                inside.append(o)
            elif k in self.enter:
                since = self.out_since.setdefault(k, now)
                if now - since > self.exit_grace_s:
                    self._finish(k, since)
        self.count = sum(1 for o in inside if not o.held)
        self.counters.add_sample(self.id, self.camera_id, ts_ms, self.count)
        waits = {o.key: now - self.enter[o.key] for o in inside}
        longest = max(waits.values(), default=0.0)
        avg = self.avg_wait()
        base = {"count": self.count, "max_people": self.max_people}
        if avg is not None:
            base["avg_wait_s"] = round(avg)
        # too many people, sustained
        if self.count > self.max_people:
            self.under_since = None
            if self.over_since is None:
                self.over_since = now
            if now - self.over_since >= self.sustain_s and self.can_fire(None, now):
                ev = self.make_event(ts_ms, None, title=f"Hàng chờ quá dài ({self.count}/{self.max_people} người)",
                                     extra={**base, "longest_wait_s": round(longest)})
                ev.bbox = _union(inside)
                ev.label = f"{self.count} người"
                events.append(ev)
        elif self.over_since is not None:  # a missed detection does not restart the sustain timer
            self.under_since = self.under_since if self.under_since is not None else now
            if now - self.under_since >= self.under_grace_s:
                self.over_since = self.under_since = None
        # one person waiting too long
        too_long = set()
        if self.max_wait_s > 0:
            for o in inside:
                w = waits[o.key]
                if w < self.max_wait_s:
                    continue
                too_long.add(o.key)
                if o.held or self.track_fired(o.key) or not self.can_fire_track(o.key, now):
                    continue
                rule_last = self._rule_last  # a per-person event must not hold back the queue-length one
                events.append(self.make_event(ts_ms, o, title=f"Khách chờ quá lâu ({_mmss(w)})",
                                              extra={**base, "wait_s": round(w)}, label=_mmss(w)))
                self._rule_last = rule_last
        for o in inside:
            self.labels[o.key] = _mmss(waits[o.key])
        self.violating = too_long | ({o.key for o in inside} if self.over_since is not None else set())
        self.texts = [f"{self.name}: {self.count} người · chờ lâu nhất {_mmss(longest)}"
                      + (f" · TB {_mmss(avg)}" if avg is not None else "")]
        return events

    def can_fire_track(self, key: TrackKey, now: float) -> bool:
        """Per-person events ignore the queue-length cooldown (only the per-track one)."""
        return now - self._track_last.get(key, -1e18) >= self.track_cooldown_s

    def on_track_gone(self, key: TrackKey, ts_ms: int) -> list[Event]:
        if key in self.enter:
            self._finish(key, self.out_since.get(key, self.seen.get(key, ts_ms / 1000.0)))
        return []


class PersonDown(Rule):
    """Người ngã / nằm (beta, side or oblique cameras; not for cameras looking straight down). A person box that is
    lying (pixel width >= `lying_ratio` x height) and still (centre moves < max_move) for `min_down_s` -> event.
    require_fall (default): the same track was seen standing (height >= 1.4 x width) within `fall_window_s` before,
    i.e. a fall, not someone already lying / sitting low when first seen. Optional polygon limits the area."""
    type = "person_down"
    event_type = "person_down"
    title = "Phát hiện người ngã"
    severity = "critical"
    default_confidence = 0.35
    default_cooldown_s = 60.0
    stand_ratio = 1.4
    per_object = True

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.lying_ratio = max(0.6, self._float("lying_ratio", 1.1))
        self.min_down_s = max(1.0, self._float("min_down_s", 5.0))
        self.max_move = self._float("max_move", 0.04)
        self.require_fall = bool(self.cfg.get("require_fall", True))
        self.fall_window_s = max(1.0, self._float("fall_window_s", 10.0))
        self.frame_aspect = 16 / 9  # width / height of the frame; set by CameraRules from the boxes message
        self.stood: dict[TrackKey, float] = {}
        self.down: dict[TrackKey, tuple[float, Point]] = {}

    def per_track_state(self) -> Iterable[str]:
        return ("stood", "down")

    def ratio(self, o: Obj) -> float:
        """pixel width / height of the box."""
        return (o.w * self.frame_aspect) / o.h if o.h > 0 else 0.0

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        present = {o.key for o in objs}
        for o in objs:
            k = o.key
            if o.held or not self.in_zone(o):
                continue
            if k not in self.stood and k not in self.down:
                # a fall changes the box shape at once: the tracker often gives the fallen person a new id. Carry the
                # "seen standing" time over from a track lost right there (else require_fall never sees a fall)
                prev = self.predecessor(o, now, present, max_gap_s=2.0, dist=1.0)
                if prev is not None and prev in self.stood:
                    self.stood[k] = self.stood[prev]
                    if self.track_fired(prev):
                        self._track_last[k] = self._track_last[prev]
            r = self.ratio(o)
            if r > 0 and 1.0 / r >= self.stand_ratio:
                self.stood[k] = now
                self.down.pop(k, None)
                self.violating.discard(k)
                continue
            if r < self.lying_ratio:
                self.down.pop(k, None)
                continue
            if self.require_fall and now - self.stood.get(k, -1e18) > self.fall_window_s and k not in self.down:
                continue  # lying since we first saw it (or standing too long ago): not a fall
            start = self.down.get(k)
            c = o.center
            if start is None or ((c[0] - start[1][0]) ** 2 + (c[1] - start[1][1]) ** 2) ** 0.5 > self.max_move:
                self.down[k] = (now, c)  # first lying frame / still moving: (re)start the timer
                continue
            dur = now - start[0]
            if dur < self.min_down_s:
                continue
            self.violating.add(k)
            self.labels[k] = f"Nằm {int(dur)} s"
            if not self.track_fired(k) and self.can_fire(k, now):
                fell = now - self.stood.get(k, -1e18) <= self.fall_window_s + dur
                title = "Phát hiện người ngã" if fell else "Người nằm bất động"
                events.append(self.urgent(self.make_event(ts_ms, o, title=title, extra={
                    "down_s": round(dur, 1), "fall": fell, "ratio": round(r, 2)})))
        self.violating = {k for k in self.violating if k in self.down}
        return events


class Tailgating(FaceVoting):
    """Đi theo đuôi: people crossing the door line in `direction` (default a_to_b = along the arrow = vào) within
    `window_s` of each other form one passage. When the passage has at least one recognised registered person
    (staff / VIP) and at least one person who is not (stranger, or no face decided within `decide_wait_s` after the
    passage), the not-recognised followers raise one event: someone entered on another person's access. A blacklisted
    person in a passage always raises it."""
    type = "tailgating"
    event_type = "tailgating"
    title = "Đi theo đuôi"
    severity = "warning"
    default_cooldown_s = 0.0
    flash_s = 3.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.line: tuple[Point, Point] | None = line_or_none(self.cfg.get("line"))
        self.direction = str(self.cfg.get("direction") or "a_to_b")
        if self.direction not in ("a_to_b", "b_to_a", "both"):
            self.direction = "a_to_b"
        self.window_s = max(0.5, self._float("window_s", 3.0))
        self.decide_wait_s = max(0.0, self._float("decide_wait_s", 5.0))
        self.crosser = LineCrosser(self.line, self.cfg)
        self.groups: list[dict[str, Any]] = []  # {start, members: [(key, ts_ms, Obj)]}
        self.flash: dict[TrackKey, float] = {}
        self.ids: dict[TrackKey, dict[str, Any]] = {}  # identity of crossed tracks, kept after the track is gone

    def per_track_state(self) -> Iterable[str]:
        return tuple(super().per_track_state()) + ("flash",)

    def active(self, ts_ms: int) -> bool:
        return bool(self.line) and super().active(ts_ms)

    def reset(self) -> None:
        super().reset()
        self.groups.clear()
        self.ids.clear()
        self.crosser.forget(set())

    def _gc(self, now: float, ts_ms: int) -> list[Event]:
        for k, d in self.decided.items():  # keep identities of people in open passages before their state goes
            if any(k == m[0] for g in self.groups for m in g["members"]):
                self.ids[k] = d
        events = super()._gc(now, ts_ms)
        self.crosser.forget(set(self.seen))
        return events

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        for o in objs:
            d = self.crosser.update(o, now)
            if d is None or (self.direction != "both" and d != self.direction):
                continue
            self.flash[o.key] = now
            g = self.groups[-1] if self.groups and now - self.groups[-1]["start"] <= self.window_s else None
            if g is None:
                g = {"start": now, "members": []}
                self.groups.append(g)
            if all(m[0] != o.key for m in g["members"]):
                g["members"].append((o.key, ts_ms, o))
        for g in [g for g in self.groups if now - g["start"] >= self.window_s + self.decide_wait_s]:
            self.groups.remove(g)
            events.extend(self._judge(g, ts_ms, now))
        for k in [k for k in self.ids if not any(k == m[0] for g in self.groups for m in g["members"])]:
            del self.ids[k]
        self.violating = {k for k, t in self.flash.items() if now - t <= self.flash_s and self._suspect(k)}
        return events

    def _identity(self, k: TrackKey) -> dict[str, Any] | None:
        return self.decided.get(k) or self.ids.get(k)

    def _suspect(self, k: TrackKey) -> bool:
        d = self._identity(k)
        return not d or d.get("status") != "known" or self.is_blacklist(d)

    def _judge(self, g: dict[str, Any], ts_ms: int, now: float) -> list[Event]:
        members = g["members"]
        known, others, black = [], [], []
        for k, t, o in members:
            d = self._identity(k)
            if d and d.get("status") == "known":
                (black if self.is_blacklist(d) else known).append((k, o, d))
            else:
                others.append((k, o, d))
        if black:
            followers = black + others
        elif known and others:
            followers = others
        else:
            return []
        names = [d.get("name") for _, _, d in known if d.get("name")]
        k0, o0, _ = followers[0]
        n_str = sum(1 for _, _, d in others if d and d.get("status") == "stranger")
        title = (f"Danh sách đen đi qua cửa" if black else
                 f"Đi theo đuôi: {len(others)} người không nhận diện đi cùng {', '.join(names[:3])}")
        ev = self.make_event(ts_ms, o0, title=title, extra={
            "passage_count": len(members), "known_count": len(known), "unrecognised_count": len(others),
            "stranger_count": n_str, "known_names": names, "window_s": self.window_s})
        ev.bbox = _union([o for _, o, _ in followers] + [o for _, o, _ in known])
        ev.severity = "critical" if black else str(self.cfg.get("severity") or "warning")
        ev.crop = True
        return [ev]

    def shapes(self) -> list[dict[str, Any]]:
        if not self.line:
            return []
        return [{"points": points_json(self.line), "label": self.name,
                 "color": ALERT_COLOR if self.violating else ZONE_COLOR, "rule_id": self.id, "type": self.type}]
