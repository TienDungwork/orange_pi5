"""Rule registry (by ai_rules.type) and the per-camera rule set."""
from __future__ import annotations

import logging
from collections import deque
from typing import Any

from ..protocol import Attr, Boxes, Obj
from .base import ALERT_COLOR, VEHICLE_CLASSES, Event, Rule, RuleContext, Schedule, TrackKey
from .analytics import Heatmap
from .counting import CrowdCount, FireSmoke, LineCross, StaffAbsent
from .recognition import (FaceAttendance, FaceRecognition, FaceVoting, PlateRecognition, UnauthorizedPerson,
                          format_plate, normalize_plate)
from .people import PersonDown, QueueMonitor, Tailgating
from .traffic import ParkingOccupancy, SpeedZone, VehicleAccess
from .zone import IllegalParking, Intrusion, Loitering, VehicleDetect

LOG = logging.getLogger("aibox.rules")

RULE_TYPES: dict[str, type[Rule]] = {c.type: c for c in (
    Intrusion, CrowdCount, LineCross, Loitering, VehicleDetect, IllegalParking,
    FaceRecognition, PlateRecognition, FireSmoke, StaffAbsent, FaceAttendance, UnauthorizedPerson,
    VehicleAccess, SpeedZone, ParkingOccupancy, QueueMonitor, PersonDown, Tailgating, Heatmap,
)}

__all__ = ["RULE_TYPES", "Event", "Rule", "RuleContext", "Schedule", "CameraRules", "build_rule", "rule_optional", "rule_requires",
           "normalize_plate", "format_plate"]


def rule_optional(rule: dict[str, Any]) -> list[str]:
    """Capabilities a rule uses when a model provides them, but runs without (e.g. vehicle attributes for plates)."""
    cls = RULE_TYPES.get(str(rule.get("type")))
    return list(getattr(cls, "optional_requires", ())) if cls else []


def rule_requires(rule: dict[str, Any]) -> list[str]:
    """Capabilities a rule needs. A known type with explicit `config.classes` is narrowed to those classes (the API's
    catalog `requires` lists every vehicle class); otherwise the API's `requires` wins, else the class default."""
    cls = RULE_TYPES.get(str(rule.get("type")))
    cfg = rule.get("config") if isinstance(rule.get("config"), dict) else {}
    if cls is not None and isinstance(cfg.get("classes"), list) and cfg.get("classes"):
        return cls.requires_for(cfg)
    req = rule.get("requires")
    if isinstance(req, list) and req:
        return [str(r) for r in req]
    return cls.requires_for(cfg) if cls else []


def build_rule(rule: dict[str, Any], ctx: RuleContext) -> Rule | None:
    cls = RULE_TYPES.get(str(rule.get("type")))
    if cls is None:
        LOG.warning("rule %s: unknown type %r (ignored)", rule.get("id"), rule.get("type"))
        return None
    return cls(rule, ctx)


FACE_CLASSES = ("person", "head")  # tracks face rules work on: person boxes (coco6) or head boxes (head detector)

# LiveView colours by face identity (status known -> employee category; stranger)
IDENTITY_COLORS = {"staff": "#22c55e", "vip": "#f59e0b", "blacklist": "#dc2626", "stranger": "#f97316"}
PENDING_LABEL = "Đang nhận diện…"
NO_FACE_LABEL = "Chưa thấy mặt"
NO_FACE_AFTER_S = 10.0  # a person track with face rules but no face vote for this long shows NO_FACE_LABEL


class CameraRules:
    """All enabled rules of one camera + display state for the LiveView."""

    HISTORY_MS = 15000  # track boxes kept to redraw an event's bbox at the frame its (earlier) snapshot shows

    def __init__(self, camera_id: str, rules: list[Rule]):
        self.camera_id = camera_id
        self.rules = rules
        self.last_ts = 0
        self.history: deque[tuple[int, dict[TrackKey, Obj]]] = deque()
        self.face_rules = [r for r in rules if isinstance(r, FaceVoting)]
        self._first_seen: dict[TrackKey, int] = {}  # person track -> first frame ts (ms), only with face rules

    def on_boxes(self, msg: Boxes) -> list[Event]:
        self.last_ts = msg.ts
        self.history.append((msg.ts, {o.key: o for o in msg.objs if not o.held}))
        while self.history and msg.ts - self.history[0][0] > self.HISTORY_MS:
            self.history.popleft()
        if msg.w > 0 and msg.h > 0:
            for r in self.rules:
                if hasattr(r, "frame_aspect"):  # rules that judge box shapes in pixels (person_down)
                    r.frame_aspect = msg.w / msg.h
        if self.face_rules:
            for o in msg.objs:
                if o.cls in FACE_CLASSES:
                    self._first_seen.setdefault(o.key, msg.ts)
            if len(self._first_seen) > 512:  # forget tracks that ended long ago
                live = {o.key for o in msg.objs}
                self._first_seen = {k: t for k, t in self._first_seen.items() if k in live or msg.ts - t < 120_000}
        events: list[Event] = []
        for r in self.rules:
            try:
                events.extend(r.process(msg.ts, msg.objs))
            except Exception:
                LOG.exception("rule %s (%s) failed", r.id, r.type)
        return events

    def on_attr(self, attr: Attr) -> list[Event]:
        ts = attr.ts or self.last_ts
        events: list[Event] = []
        for r in self.rules:
            try:
                events.extend(r.attr(attr, ts))
            except Exception:
                LOG.exception("rule %s (%s) attr failed", r.id, r.type)
        return events

    def box_at(self, keys: list[TrackKey], ts: int, max_gap_ms: int = 250) -> dict[str, float] | None:
        """Box (frame-normalised x, y, w, h) of any of `keys` at frame time `ts`: interpolated between the processed
        frames around it (the snapshot may show a decoded frame the detector skipped), else the nearest one within
        max_gap_ms. None when none of the tracks is visible then."""
        hist = list(self.history)  # snapshot: appended by the engine reader thread
        for key in keys:
            before = after = None
            for t, objs in hist:
                o = objs.get(key)
                if o is None:
                    continue
                if t <= ts:
                    before = (t, o)
                elif after is None:
                    after = (t, o)
                    break
            if before and before[0] == ts:
                return before[1].frame_bbox()  # the snapped frame was processed: its own detection box
            if before and after and after[0] - before[0] <= 2 * max_gap_ms:
                (t0, a), (t1, b) = before, after
                f = (ts - t0) / max(1, t1 - t0)
                ab, bb = a.frame_bbox(), b.frame_bbox()
                return {k: round(ab[k] + f * (bb[k] - ab[k]), 4) for k in ("x", "y", "w", "h")}
            near = min((p for p in (before, after) if p), key=lambda p: abs(p[0] - ts), default=None)
            if near and abs(near[0] - ts) <= max_gap_ms:
                return near[1].frame_bbox()
        return None

    def take_shots(self) -> tuple[list[tuple[Rule, TrackKey]], list[str]]:
        """Snapshots the rules asked for (best moments) and snaps they no longer need."""
        want: list[tuple[Rule, TrackKey]] = []
        drop: list[str] = []
        for r in self.rules:
            if getattr(r, "shot_wanted", None):
                want.extend((r, k) for k in r.shot_wanted)
                r.shot_wanted.clear()
            if getattr(r, "shot_discard", None):
                drop.extend(r.shot_discard)
                r.shot_discard.clear()
        return want, drop

    def violating(self) -> set[TrackKey]:
        out: set[TrackKey] = set()
        for r in self.rules:
            out |= r.violating
        return out

    def crop_only(self, objs: list[Obj]) -> dict[str, list[int] | None] | None:
        """Per vehicle class, the only tracks the engine should crop for plate reading (None = every track), from the
        active rules that read plates: a class is unrestricted when one of them wants the whole frame, else the union
        of their in-zone tracks (a class no active rule reads gets an empty list). None = no plate rule here."""
        readers = [r for r in self.rules if r.reads_plates]
        if not readers:
            return None
        want: dict[str, set[int] | None] = {c: set() for c in VEHICLE_CLASSES}
        for r in readers:
            if not r._was_active:  # outside its schedule: reads nothing
                continue
            keys = r.plate_tracks(objs)
            for c in r.classes:
                if c not in want or want[c] is None:
                    continue
                if keys is None:
                    want[c] = None
                else:
                    want[c] |= {t for k, t in keys if k == c}
        return {c: None if v is None else sorted(v) for c, v in want.items()}

    STRANGER_PAUSE_S = 1.0  # a decided stranger (face seen, >= 5 votes over >= 1 s) is re-checked once a second

    def known_tracks(self, cls: str = "person") -> list[int]:
        """Person tracks the engine skips face crops for: identity decided as a registered person, and decided
        strangers between re-checks (every STRANGER_PAUSE_S after their last face vote: still enough to catch a
        blacklisted person walking closer, while the NPU goes to people not decided yet — with 16 cameras of
        crowds, checking every stranger 4x a second dropped ~30 % of all face checks)."""
        now = self.last_ts / 1000.0
        out: set[int] = set()
        for r in self.face_rules:
            vote_t = getattr(r, "vote_t", {})
            for (c, track), d in r.decided.items():
                if c != cls:
                    continue
                if d.get("status") == "known":
                    out.add(track)
                elif d.get("status") == "stranger" and c == "person":  # head tracks: the engine's 1 s window
                    vt = vote_t.get((c, track))
                    if vt and now - vt[-1] < self.STRANGER_PAUSE_S:
                        out.add(track)
        return sorted(out)

    def identity(self, o: Obj) -> dict[str, Any] | None:
        """Decided face identity of a track (first face rule that decided), else None."""
        for r in self.face_rules:
            d = r.decided.get(o.key)
            if d:
                return d
        return None

    def display(self, o: Obj) -> tuple[str, str | None]:
        """(label, colour or None = class colour) for the LiveView box of one object."""
        d = self.identity(o) if self.face_rules else None
        if d:
            if d.get("status") != "known":
                return "Người lạ", IDENTITY_COLORS["stranger"]
            cat = d.get("category") or "staff"
            name = d.get("name") or "?"
            if cat == "vip":
                label = f"VIP · {name}"
            elif cat == "blacklist":
                label = f"DS đen · {name}"
            else:
                code = d.get("employee_code")
                label = f"{name} · {code}" if code else name
            return label, IDENTITY_COLORS.get(cat, IDENTITY_COLORS["staff"])
        label = self.label_for(o)
        if self.face_rules and o.cls in FACE_CLASSES and label == f"{o.cls} {o.track}":
            voted = any(r.votes.get(o.key) for r in self.face_rules)
            age_s = (self.last_ts - self._first_seen.get(o.key, self.last_ts)) / 1000.0
            label = PENDING_LABEL if voted or age_s < NO_FACE_AFTER_S else NO_FACE_LABEL
        return label, None

    def label_for(self, o: Obj) -> str:
        for r in self.rules:
            lab = r.labels.get(o.key)
            if lab:
                return lab
        return f"{o.cls} {o.track}"

    def shapes(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in self.rules:
            if r._was_active:
                out.extend(r.shapes())
        return out

    def texts(self) -> list[str]:
        out: list[str] = []
        for r in self.rules:
            out.extend(r.texts)
        return out


ALERT = ALERT_COLOR
