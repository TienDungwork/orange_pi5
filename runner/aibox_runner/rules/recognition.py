"""Face rules (face_recognition, face_attendance, unauthorized_person) and plate_recognition: per-track votes over
crop-model attributes (engine `attr` messages: kind face_emb with `vec`, kind plate with `text`)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Iterable

from ..attendance import MODES, AttendanceStore
import logging

from ..protocol import Attr, Obj
from ..geometry import polygon_or_none
from .base import VEHICLE_CLASSES, Event, Rule, TrackKey, source_event_id

LOG = logging.getLogger("aibox.rules")

# ---------------------------------------------------------------------------------------------- faces

CATEGORIES = ("staff", "vip", "blacklist")  # employees.category (people registry / watchlist)


def cosine_best(vec: Any, ctx) -> tuple[dict[str, Any] | None, float]:
    """Best matching employee for an embedding (cosine similarity on unit vectors)."""
    import numpy as np
    matrix, owners = ctx.employee_matrix()
    if not owners:
        return None, 0.0
    v = np.asarray(vec, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    if n == 0 or v.size != matrix.shape[1]:
        return None, 0.0
    sims = matrix @ (v / n)
    i = int(np.argmax(sims))
    return owners[i], float(sims[i])


def category_of(emp: dict[str, Any]) -> str:
    c = str(emp.get("category") or "staff")
    return c if c in CATEGORIES else "staff"


class FaceVoting(Rule):
    """Shared face identity per person track. Each face_emb attribute votes for its best employee
    (cosine >= similarity) or 'stranger'; after min_votes the majority decides (a known identity needs > half of
    the votes, a sliding window of 15). `decided[key]` = {status: known|stranger, name, employee_id, employee_code,
    department, category (staff|vip|blacklist), similarity, votes, total_votes}. Subclasses act in on_decision()
    (attribute time) and on_frame() (box time)."""
    severity = "info"
    per_object = True
    default_classes = ("person", "head")  # person boxes (coco6) or head boxes (head detector)
    STRANGER = "__stranger__"
    # faces are cut from the decoded frame: at 1080p a face has 1.5x the pixels across of 720p before ArcFace scales it
    # to 112 x 112 (FullHD cameras: median face ~32 px at 720p -> ~48 px); the engine default is 1080p since v0.7.3,
    # kept so a box started with --snap 1280x720 still decodes face cameras at 1080p
    decode_snap = (1920, 1080)
    auto_fps_max = 15.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.similarity = self._float("similarity", 0.5)
        self.min_votes = max(1, self._int("min_votes", 3))
        self.min_quality = self._float("min_quality", 0.3)  # below: profile / blurred faces (q≈0), strong matches only
        # fast path for a known person (a face is often clear for only ~1 s, e.g. someone glancing up at a ceiling
        # camera): one clear vote (q >= fast_quality) at similarity >= similarity + fast_margin, or two agreeing
        # votes at >= similarity, decide at once. Strangers still need min_votes.
        self.fast_quality = self._float("fast_quality", 0.5)
        self.fast_margin = self._float("fast_margin", 0.1)
        # a stranger needs more evidence than a known person: the first small faces of a registered person far away
        # vote "stranger" (a false stranger alert); >= min_stranger_votes votes spanning >= min_stranger_span_s.
        # Head pipeline: each vote is already the best face of a 1 s window (engine --face-window), so 3 votes
        # (~3 s) are strong evidence; person pipeline: ~4 votes a second, the 1 s span is the guard.
        self.min_stranger_votes = max(self.min_votes, self._int("min_stranger_votes", 3))
        self.min_stranger_span_s = max(0.0, self._float("min_stranger_span_s", 1.0))
        # head boxes: one vote = the best face of a 1 s window, so a 2-3 s pass gives ~2 votes and the face crops are
        # tighter (lower q, higher genuine similarity). ChokePoint 20 enrolled + 5 strangers (2026-10-22): with the
        # person settings 43/100 decided; a clear single vote at any quality -> 99/100, 0 wrong, 0 false accepts.
        self.head_fast_quality = self._float("head_fast_quality", 0.0)
        self.head_stranger_votes = max(1, self._int("head_stranger_votes", 2))
        self.vote_t: dict[TrackKey, list[float]] = {}
        self.qual: dict[TrackKey, list[float]] = {}
        self.votes: dict[TrackKey, list[tuple[str, float]]] = {}
        self.best: dict[TrackKey, dict[str, tuple[dict[str, Any], float]]] = {}
        self.decided: dict[TrackKey, dict[str, Any]] = {}
        self.fired_as: dict[TrackKey, set[str]] = {}  # what a track's events said ("stranger", "known:<id>", ...)

    @classmethod
    def requires_for(cls, cfg: dict[str, Any]) -> list[str]:
        # either detector: "a|b" = any of (a head detector box, else a person box from coco6)
        return ["detect:head|detect:person", "face:detect", "face:embed"]

    def per_track_state(self) -> Iterable[str]:
        return ("votes", "best", "decided", "qual", "fired_as", "vote_t")

    def may_fire_as(self, key: TrackKey, tag: str, upgrade_from: tuple[str, ...] = ()) -> bool:
        """One event per track, except: a blacklisted identity always gets its (one) event, and a track whose events
        said only `upgrade_from` (a stranger / not identified yet) gets one more when the faces decide otherwise -
        e.g. a person first voted a stranger at a distance, then recognised as a blacklisted one."""
        done = self.fired_as.get(key, set())
        if tag in done:
            return False
        if not done or tag.startswith("blacklist"):
            return True
        return bool(upgrade_from) and done <= set(upgrade_from)

    def fired(self, key: TrackKey, tag: str) -> None:
        self.fired_as.setdefault(key, set()).add(tag)

    def ident_tag(self, d: dict[str, Any]) -> str:
        if d.get("status") != "known":
            return "stranger"
        return ("blacklist:" if self.is_blacklist(d) else "known:") + str(d.get("employee_id"))

    def on_attr(self, attr: Attr, ts_ms: int, now: float) -> list[Event]:
        if attr.kind != "face_emb" or not attr.vec:
            return []
        key = (attr.cls or "person", attr.track)
        emp, sim = cosine_best(attr.vec, self.ctx)
        # A low-quality face (profile, blur: q < min_quality) votes only as a clear known match (>= similarity +
        # fast_margin), never as a stranger. ChokePoint, side camera (q mostly 0): genuine similarity median 0.68-0.74,
        # best impostor <= 0.29 at any quality; dropping those faces left 20 of 20 people there undecided.
        if attr.q is not None and attr.q < self.min_quality and (emp is None or sim < self.similarity + self.fast_margin):
            return []
        if emp is not None and sim >= self.similarity:
            ident = str(emp.get("id"))
            b = self.best.setdefault(key, {})
            if ident not in b or sim > b[ident][1]:
                b[ident] = (emp, sim)
        else:
            ident = self.STRANGER
        votes = self.votes.setdefault(key, [])
        votes.append((ident, sim))
        del votes[:-15]  # sliding window
        q = self.qual.setdefault(key, [])
        q.append(attr.q if attr.q is not None else 1.0)
        del q[:-15]
        vt = self.vote_t.setdefault(key, [])
        vt.append(now)
        del vt[:-15]
        self._decide(key)
        self.seen[key] = now  # a face vote keeps the track's state alive (its box score may be low meanwhile)
        return self.on_decision(key, ts_ms, now)

    def candidates(self, now: float, objs: list[Obj]) -> list[Obj]:
        """As Rule.candidates, but a track with face votes or a decided identity stays alive while its box is
        present at any score (a person bending down at a ceiling camera drops below the box confidence; dropping the
        identity then would also leave the engine skipping the track's faces)."""
        out = super().candidates(now, objs)
        for o in objs:
            if o.key in self.decided or o.key in self.votes:
                self.seen[o.key] = now
                self.boxes[o.key] = o
        return out

    def _fast_known(self, key: TrackKey) -> str | None:
        votes, quals = self.votes.get(key) or [], self.qual.get(key) or []
        known = [(i, s, q) for (i, s), q in zip(votes, quals) if i != self.STRANGER]
        fq = self.head_fast_quality if key[0] == "head" else self.fast_quality
        for i, s, q in known:
            if q >= fq and s >= self.similarity + self.fast_margin:
                return i
        agree = Counter(i for i, _, _ in known)
        if agree:
            i, n = agree.most_common(1)[0]
            if n >= 2 and n * 2 > len(votes):
                return i
        return None

    def _decide(self, key: TrackKey) -> None:
        votes = self.votes.get(key) or []
        if key not in self.decided or self.decided[key].get("status") != "known":
            fast = self._fast_known(key)
            if fast is not None:
                emp, sim = self.best[key][fast]
                self._set_known(key, emp, sim, sum(1 for i, _ in votes if i == fast), len(votes))
                return
        head = key[0] == "head"
        if len(votes) < (min(self.min_votes, self.head_stranger_votes) if head else self.min_votes):
            return
        counts = Counter(i for i, _ in votes)
        ident, n = counts.most_common(1)[0]
        if ident != self.STRANGER and n * 2 > len(votes):
            emp, sim = self.best[key][ident]
            self._set_known(key, emp, sim, n, len(votes))
            return
        else:
            known = [(i, c) for i, c in counts.items() if i != self.STRANGER]
            if known and max(c for _, c in known) * 2 >= len(votes):
                return  # undecided: wait for more votes
            vt = self.vote_t.get(key) or [0.0]
            need = self.head_stranger_votes if head else self.min_stranger_votes
            if len(votes) < need or (not head and vt[-1] - vt[0] < self.min_stranger_span_s):
                return  # a stranger needs more / longer evidence
            d = {"status": "stranger", "name": "Người lạ", "votes": counts[self.STRANGER], "total_votes": len(votes),
                 "similarity": round(max(s for _, s in votes), 4)}
        self.decided[key] = d
        self.labels[key] = d["name"] or "?"

    def _set_known(self, key: TrackKey, emp: dict[str, Any], sim: float, n: int, total: int) -> None:
        d = {"status": "known", "name": str(emp.get("name") or ""), "employee_id": emp.get("id"),
             "employee_code": emp.get("code"), "department": emp.get("department"), "category": category_of(emp),
             "similarity": round(sim, 4), "votes": n, "total_votes": total}
        if self.decided.get(key, {}).get("employee_id") != d["employee_id"]:
            LOG.info("rule %s: track %s recognised as %s (sim %.2f, %d/%d votes)", self.id, key[1], d["name"], sim, n, total)
        self.decided[key] = d
        self.labels[key] = d["name"] or "?"

    def on_decision(self, key: TrackKey, ts_ms: int, now: float) -> list[Event]:
        return []

    @staticmethod
    def is_blacklist(d: dict[str, Any] | None) -> bool:
        return bool(d) and d.get("status") == "known" and d.get("category") == "blacklist"


def _known_title(d: dict[str, Any]) -> tuple[str, str]:
    """(title, severity) of a recognised person by watchlist category."""
    if d.get("category") == "blacklist":
        return f"Danh sách đen: {d['name']}", "critical"
    if d.get("category") == "vip":
        return f"Khách VIP: {d['name']}", "info"
    return f"Nhân viên: {d['name']}", ""


class FaceRecognition(FaceVoting):
    """Recognise employees / strangers. alert_on: stranger (default) | known (any registered person) | vip |
    blacklist | all. A blacklisted person ALWAYS alerts (severity critical); VIP events are info. Optional polygon
    gates the event on the person's bbox centre. One event per track."""
    type = "face_recognition"
    event_type = "face"
    title = "Nhận diện khuôn mặt"

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.alert_on = str(self.cfg.get("alert_on") or "stranger")

    def _alerting(self, d: dict[str, Any]) -> bool:
        if self.is_blacklist(d) or self.alert_on == "all":
            return True
        if self.alert_on in ("vip", "blacklist"):
            return d["status"] == "known" and d.get("category") == self.alert_on
        return d["status"] == self.alert_on

    def on_decision(self, key: TrackKey, ts_ms: int, now: float) -> list[Event]:
        return self._maybe_fire(key, ts_ms, now)

    def _maybe_fire(self, key: TrackKey, ts_ms: int, now: float) -> list[Event]:
        d = self.decided.get(key)
        o = self.boxes.get(key)
        if d is None:
            return []
        if self._alerting(d):
            self.violating.add(key)
        else:
            self.violating.discard(key)
        if o is None or o.held or not self._alerting(d) or not self.in_zone(o):
            return []
        tag = self.ident_tag(d)
        if not self.may_fire_as(key, tag, upgrade_from=("stranger",)):
            return []
        self.fired(key, tag)
        sev = ""
        if d["status"] == "known":
            title, sev = _known_title(d)
        else:
            title = "Phát hiện người lạ"
        ev = self.make_event(ts_ms, o, title=title, extra=dict(d), label=self.labels.get(key))
        if sev:
            ev.severity = sev if sev == "critical" else str(self.cfg.get("severity") or sev)
        if sev == "critical":
            self.urgent(ev)
        ev.crop = True
        return [ev]

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        for o in objs:
            if o.key in self.decided:
                events.extend(self._maybe_fire(o.key, ts_ms, now))
        return events


class FaceAttendance(FaceVoting):
    """Điểm danh khuôn mặt. A recognised *staff* member (inside the optional polygon) is recorded in the shared
    AttendanceStore: mode check_in (first seen of the day), check_out (last seen) or both. Each track counts once;
    while it stays visible the check-out time follows it. The first check-in of the day raises an `attendance`
    event (checkin_event, default true) with the snapshot + face crop; that event's photo becomes the attendance
    photo. Later recognitions on this camera raise a "Nhận diện" sighting event (sighting_event, default true), at
    most once per person per sighting_cooldown_min minutes (default 10). VIPs are ignored, a blacklisted person
    always raises a critical event."""
    type = "face_attendance"
    event_type = "attendance"
    title = "Điểm danh"
    default_cooldown_s = 0.0
    touch_every_s = 5.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        mode = str(self.cfg.get("mode") or "both")
        self.mode = mode if mode in MODES else "both"
        self.checkin_event = bool(self.cfg.get("checkin_event", True))
        self.sighting_event = bool(self.cfg.get("sighting_event", True))
        self.sighting_cooldown_s = max(0.0, self._float("sighting_cooldown_min", 10.0)) * 60.0
        self.sighted: dict[Any, float] = {}  # employee id -> last attendance event time on this camera (s)
        self.recorded: dict[TrackKey, float] = {}   # track -> last check-out update
        # the runner replaces this private store with its shared, persisted one
        self.attendance: AttendanceStore = AttendanceStore()

    def per_track_state(self) -> Iterable[str]:
        return ("votes", "best", "decided", "qual", "recorded")

    def on_decision(self, key: TrackKey, ts_ms: int, now: float) -> list[Event]:
        o = self.boxes.get(key)
        return self._handle(key, o, ts_ms, now) if o is not None else []

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        for o in objs:
            if o.key in self.decided:
                events.extend(self._handle(o.key, o, ts_ms, now))
        return events

    def _handle(self, key: TrackKey, o: Obj, ts_ms: int, now: float) -> list[Event]:
        d = self.decided.get(key)
        if d is None or o.held or not self.in_zone(o):
            return []
        if self.is_blacklist(d):
            self.violating.add(key)
            tag = self.ident_tag(d)
            if not self.may_fire_as(key, tag):
                return []
            self.fired(key, tag)
            title, sev = _known_title(d)
            ev = self.make_event(ts_ms, o, title=title, extra={**d, "kind": "blacklist"}, label=self.labels.get(key))
            ev.severity, ev.crop = sev, True
            return [self.urgent(ev)]
        if d["status"] != "known" or d.get("category") != "staff":
            return []
        emp_id = d.get("employee_id")
        if key in self.recorded:
            if now - self.recorded[key] >= self.touch_every_s:
                self.recorded[key] = now
                self.attendance.touch(emp_id, self.camera_id, ts_ms, self.mode)
            return []
        self.recorded[key] = now
        first = self.attendance.sight(emp_id, self.camera_id, ts_ms, self.mode, rule_id=self.id)
        if first and self.checkin_event:
            ev = self.make_event(ts_ms, o, title=f"Điểm danh vào: {d['name']}", label=self.labels.get(key),
                                 extra={**d, "kind": "check_in", "mode": self.mode})
            ev.crop = True
            self.attendance.set_first_event(emp_id, ts_ms, source_event_id(ev))
            self.sighted[emp_id] = now
            return [ev]
        if not self.sighting_event or now - self.sighted.get(emp_id, -1e18) < self.sighting_cooldown_s:
            return []
        self.sighted[emp_id] = now
        ev = self.make_event(ts_ms, o, title=f"Nhận diện: {d['name']}", label=self.labels.get(key),
                             extra={**d, "kind": "sighting", "mode": self.mode})
        ev.crop = True
        return [ev]


class UnauthorizedPerson(FaceVoting):
    """Người lạ / không được phép vào vùng: a person whose bbox centre is inside the polygon (none = whole frame)
    alerts once per track when the face votes decide: a stranger; a blacklisted person (always); a registered person
    who is not allowed (allowed_employees ids and/or allowed_departments; both empty = every registered person is
    allowed; VIPs allowed when allow_vip). alert_unknown (default true): no decision within unknown_timeout_s
    seconds of entering the zone (face not visible / not enough votes) also alerts."""
    zone_required = True
    type = "unauthorized_person"
    event_type = "unauthorized"
    title = "Người không được phép vào vùng"
    severity = "warning"
    default_cooldown_s = 5.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.allowed_ids = {str(v) for v in self.cfg.get("allowed_employees") or [] if v is not None}
        self.allowed_departments = {str(v).strip().casefold() for v in self.cfg.get("allowed_departments") or []
                                    if str(v or "").strip()}
        self.allow_vip = bool(self.cfg.get("allow_vip", True))
        self.alert_unknown = bool(self.cfg.get("alert_unknown", True))
        self.unknown_timeout_s = max(1.0, self._float("unknown_timeout_s", 10.0))
        self.enter: dict[TrackKey, float] = {}

    def per_track_state(self) -> Iterable[str]:
        return ("votes", "best", "decided", "qual", "enter")

    def allowed(self, d: dict[str, Any]) -> bool:
        if d.get("status") != "known" or d.get("category") == "blacklist":
            return False
        if d.get("category") == "vip":  # VIPs: allow_vip, or listed by id
            return self.allow_vip or str(d.get("employee_id")) in self.allowed_ids
        if not self.allowed_ids and not self.allowed_departments:
            return True
        if str(d.get("employee_id")) in self.allowed_ids:
            return True
        dept = str(d.get("department") or "").strip().casefold()
        return bool(dept) and dept in self.allowed_departments

    def _reason(self, d: dict[str, Any] | None) -> str | None:
        if d is None:
            return None
        if self.is_blacklist(d):
            return "blacklist"
        if d["status"] == "stranger":
            return "stranger"
        return None if self.allowed(d) else "not_allowed"

    def on_decision(self, key: TrackKey, ts_ms: int, now: float) -> list[Event]:
        o = self.boxes.get(key)
        return self._check(key, o, ts_ms, now) if o is not None else []

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        events: list[Event] = []
        present = set()
        for o in objs:
            present.add(o.key)
            if o.held:
                continue
            if self.in_zone(o):
                self.enter.setdefault(o.key, now)
            else:
                self.enter.pop(o.key, None)
                self.violating.discard(o.key)
                continue
            events.extend(self._check(o.key, o, ts_ms, now))
        self.violating &= present
        return events

    def _check(self, key: TrackKey, o: Obj, ts_ms: int, now: float) -> list[Event]:
        if o.held or key not in self.enter:
            return []
        d = self.decided.get(key)
        reason = self._reason(d)
        if reason is None and d is None and self.alert_unknown and now - self.enter[key] >= self.unknown_timeout_s:
            reason = "unknown"
        if reason is None:
            if d is not None:
                self.violating.discard(key)
            return []
        self.violating.add(key)
        tag = self.ident_tag(d) if reason == "blacklist" else reason
        # "unknown" (no decision within unknown_timeout_s) is followed by one event once the faces decide
        if not self.may_fire_as(key, tag, upgrade_from=("unknown",)):
            return []
        self.fired(key, tag)
        dwell = round(now - self.enter[key], 1)
        if reason == "unknown":
            extra = {"status": "unknown", "name": "Không rõ danh tính", "reason": reason, "dwell_s": dwell}
            title = "Người không xác định trong vùng"
        else:
            extra = {**(d or {}), "reason": reason, "dwell_s": dwell}
            title = {"blacklist": f"Danh sách đen trong vùng: {extra.get('name')}",
                     "stranger": "Người lạ vào vùng cấm",
                     "not_allowed": f"Không được phép vào vùng: {extra.get('name')}"}[reason]
        ev = self.make_event(ts_ms, o, title=title, extra=extra, label=self.labels.get(key) or extra["name"])
        if reason == "blacklist":
            ev.severity = "critical"
            self.urgent(ev)
        ev.crop = True
        return [ev]


# ---------------------------------------------------------------------------------------------- plates

_PLATE_CLEAN = re.compile(r"[^0-9A-Z]")


def normalize_plate(text: Any) -> str:
    """Upper-case, drop '-', '.', spaces and anything not [0-9A-Z] (same rule as the API's plates table)."""
    return _PLATE_CLEAN.sub("", str(text or "").upper().replace("Đ", "D"))


def format_plate(plate: str) -> str:
    """30A12345 -> 30A-123.45, 30A1234 -> 30A-1234, 29X112345 -> 29X1-123.45 (display only)."""
    m = re.fullmatch(r"(\d{2}[A-Z]{1,2}\d?)(\d{5})", plate)
    if m:
        d = m.group(2)
        return f"{m.group(1)}-{d[:3]}.{d[3:]}"
    m = re.fullmatch(r"(\d{2}[A-Z]{1,2}\d?)(\d{4})", plate)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return plate


_PLATE_STYLES = ("NNCNNNNN", "NNCNNNNNN", "CCNNNN", "NNCNNNN", "NNCCNNNN", "NNCCNNNNN")


def plate_is_good(text: str) -> bool:
    """One of the Vietnamese plate layouts (N digit, C letter) — same check as the engine / the pi5 ALPR."""
    return any(len(text) == len(st) and all(ch.isdigit() if s == "N" else ch.isalpha() for ch, s in zip(text, st))
               for st in _PLATE_STYLES)


class PlateRecognition(Rule):
    """plate attrs (engine plate_det -> plate_ocr, one read per vehicle crop) vote per vehicle. A read weighs
    conf (plate score x mean character score) x 1.5 when it has a valid Vietnamese layout x log(1 + plate area px), as
    the pi5 ALPR. Decided as soon as `min_agree` identical valid reads exist, else after min_reads reads with a > 50 %
    weighted majority, else - with a zone - as soon as the vehicle has left the zone (reads stop there), else when the
    track disappears with at least one read (preferring a valid text).
    A vehicle can carry several tracks: the engine tracks per class (a pickup flips car <-> truck) and loses small
    motorbikes for a few frames. Two tracks overlapping in the same frame, or a track starting where another was just
    lost, share one vote / one event. One event per plate per camera within max(cooldown_s, 10 s) (instead of a
    rule-wide cooldown, which dropped other vehicles' events). vehicle_attr attrs (brand / color / seat) of the same
    vehicle go into the event. alert_on: all | blacklist (default) | unknown (not on the white list)."""
    type = "plate_recognition"
    event_type = "plate"
    title = "Nhận diện biển số"
    severity = "info"
    default_classes = VEHICLE_CLASSES
    default_confidence = 0.4
    optional_requires = ("vehicle:attr",)
    auto_fps_max = 15.0
    decode_snap = (1920, 1080)  # decoded at up to 1080p (also the engine default since v0.7.3): 17 % more plates than 720p
    exit_frames = 2      # frames outside the zone (after being inside) before deciding from the votes
    lost_s = 1.0         # vehicle not seen for this long (gone inside the zone / occluded): decide, not at track GC
    link_s = 0.6         # a track starting this soon where an undecided one was lost continues that vehicle
    link_iou = 0.6       # two tracks overlapping this much in one frame are one vehicle
    min_dedupe_s = 10.0  # same plate on this camera: one event within max(cooldown_s, this)
    zone_read_interval_s = 0.15  # with a zone the engine reads only vehicles inside it, so it can read them more often
    # one event per passing vehicle (~100 a minute on a busy road): a 1280 px overview (~3x smaller than 1080p at
    # q85); the plate crop is cut from the full-size snapshot
    image_max_w = 1280
    takes_shots = True   # snapshot at the best plate read (the event image), not at the (later) event
    max_shots = 4        # snapshots per vehicle at most (each better read replaces the previous one)
    shot_gap_ms = 300
    VEHICLE_STATE = ("votes", "counts", "vattr", "reads", "decided", "was_in_zone", "out_frames", "best_read",
                     "shot_n", "shot_plate")

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self.alert_on = str(self.cfg.get("alert_on") or "blacklist")
        self.min_reads = max(1, self._int("min_reads", 3))
        self.min_agree = max(1, self._int("min_agree", 2))
        self.min_text_conf = self._float("min_text_conf", 0.2)
        self.dedupe_s = max(self.cooldown_s, self.min_dedupe_s)
        # per vehicle (keyed by its root track)
        self.votes: dict[TrackKey, Counter] = {}
        self.counts: dict[TrackKey, Counter] = {}  # identical reads per text
        self.vattr: dict[TrackKey, dict[str, Any]] = {}
        self.reads: dict[TrackKey, int] = {}
        self.decided: dict[TrackKey, dict[str, Any]] = {}
        self.was_in_zone: dict[TrackKey, bool] = {}
        self.out_frames: dict[TrackKey, int] = {}
        self.members: dict[TrackKey, set[TrackKey]] = {}
        # per track
        self.alias: dict[TrackKey, TrackKey] = {}  # track -> the vehicle (root track) it belongs to
        self.first: dict[TrackKey, float] = {}
        self.best_read: dict[TrackKey, tuple[float, int]] = {}  # (conf x area, ts) of the read behind the shot
        self.shot_n: dict[TrackKey, int] = {}
        self.shot_plate: dict[TrackKey, tuple[int, dict[str, float], TrackKey]] = {}  # the shot's read: ts, plate box, track
        self.shots: dict[TrackKey, str] = {}  # vehicle -> snap req (the runner sends the snap)
        self.shot_wanted: list[TrackKey] = []
        self.shot_discard: list[str] = []
        self.plate_last: dict[str, float] = {}
        self.lists: dict[str, dict[str, Any]] = {}
        self.set_context(self.ctx)

    def set_context(self, ctx) -> None:
        super().set_context(ctx)
        self.lists = {}
        for p in ctx.plates:
            n = normalize_plate(p.get("plate"))
            if n:
                self.lists[n] = p

    @classmethod
    def requires_for(cls, cfg: dict[str, Any]) -> list[str]:
        return Rule.requires_for.__func__(cls, cfg) + ["plate:detect", "plate:read"]

    @classmethod
    def plate_interval_for(cls, cfg: dict[str, Any]) -> float | None:
        """Engine plate read interval this rule wants on its camera (None = the engine default)."""
        return cls.zone_read_interval_s if polygon_or_none(cfg.get("polygon")) else None

    def per_track_state(self) -> Iterable[str]:
        return ("first", "alias")  # vehicle state is dropped in _gc once every track of the vehicle is gone

    def reset(self) -> None:
        super().reset()
        for name in self.VEHICLE_STATE + ("members",):
            getattr(self, name).clear()
        self.shot_discard.extend(self.shots.values())
        self.shots.clear()

    def set_shot(self, key: TrackKey, req: str, ts: int, box: dict[str, float] | None,
                 track: TrackKey | None = None) -> None:
        """The runner sent snap `req` for vehicle `key` (asked via shot_wanted) right after the read at `ts` of
        `track` (the vehicle's track the read came from)."""
        old = self.shots.get(key)
        if old:
            self.shot_discard.append(old)
        self.shots[key] = req
        if box:
            self.shot_plate[key] = (ts, box, track or key)
        else:
            self.shot_plate.pop(key, None)

    @property
    def reads_plates(self) -> bool:
        return True

    def plate_tracks(self, objs: list[Obj]) -> set[TrackKey] | None:
        """With a zone: detection and tracking stay whole-frame, but only vehicles whose box centre is inside the zone
        (and whose plate is not decided yet) get their plate read. No zone = every vehicle."""
        if not self.polygon:
            return None
        return {o.key for o in objs
                if o.cls in self.classes and self.root(o.key) not in self.decided and self.in_zone(o)}

    # ------------------------------------------------------------------ vehicles (tracks of one vehicle)
    def root(self, key: TrackKey) -> TrackKey:
        while key in self.alias:
            key = self.alias[key]
        return key

    def _members(self, root: TrackKey) -> set[TrackKey]:
        return self.members.get(root) or {root}

    def _link(self, a: TrackKey, b: TrackKey) -> None:
        """a and b are one vehicle: merge a's vehicle into b's (a decided vehicle stays the root)."""
        a, b = self.root(a), self.root(b)
        if a == b or (a in self.decided and b in self.decided):
            return  # two decided vehicles stay apart (the same plate is caught by the per-plate dedupe)
        if a in self.decided and b not in self.decided:
            a, b = b, a
        self.alias[a] = b
        self.members[b] = self._members(b) | self.members.pop(a, {a})
        for name in ("votes", "counts"):
            src = getattr(self, name).pop(a, None)
            if src:
                getattr(self, name).setdefault(b, Counter()).update(src)
        self.reads[b] = self.reads.get(b, 0) + self.reads.pop(a, 0)
        va = self.vattr.pop(a, None)
        if va and (va.get("attr_conf") or 0) > (self.vattr.get(b, {}).get("attr_conf") or 0):
            self.vattr[b] = va
        if self.was_in_zone.pop(a, False):
            self.was_in_zone[b] = True
        self.out_frames.pop(a, None)
        self.decided.pop(a, None)
        for name in ("best_read", "shot_n", "shot_plate"):
            v = getattr(self, name).pop(a, None)
            if v is not None and b not in getattr(self, name):
                getattr(self, name)[b] = v
        if a in self.shots:
            if b in self.shots:
                self.shot_discard.append(self.shots.pop(a))
            else:
                self.shots[b] = self.shots.pop(a)
        if a in self._track_last:
            self._track_last[b] = max(self._track_last.pop(a), self._track_last.get(b, -1e18))
        if b in self.decided:
            for m in self._members(b):
                self.labels[m] = self.decided[b]["plate_display"]

    def _link_tracks(self, now: float, objs: list[Obj]) -> None:
        live = [o for o in objs if not o.held]
        keys = {o.key for o in objs}
        for o in live:  # a new track where an undecided one was lost moments ago (ID switch / small motorbike re-found)
            if o.key in self.first:
                continue
            self.first[o.key] = now
            moto = o.cls == "motorbike"
            best, best_d = None, 1e9
            for k, t in self.seen.items():
                if k in keys or now - t > self.link_s or (k[0] == "motorbike") != moto or self.root(k) in self.decided:
                    continue
                p = self.boxes.get(k)
                if p is None or not 0.5 <= (o.w * o.h) / max(1e-9, p.w * p.h) <= 2.0:
                    continue
                (ax, ay), (bx, by) = o.anchor, p.anchor
                d = math.hypot(ax - bx, ay - by)
                if d <= 0.35 * max(p.w, p.h) and d < best_d:
                    best, best_d = k, d
            if best is not None:
                self._link(o.key, best)
        for i, a in enumerate(live):  # one vehicle, two class tracks (car <-> truck / bus); same class = two vehicles
            for b in live[i + 1:]:  # (the detector's NMS already merged same-class duplicates)
                if a.cls != b.cls and self.root(a.key) != self.root(b.key) and _iou(a, b) >= self.link_iou:
                    older, newer = (a, b) if self.first.get(a.key, now) <= self.first.get(b.key, now) else (b, a)
                    self._link(newer.key, older.key)

    def _latest_box(self, root: TrackKey) -> Obj | None:
        ms = [m for m in self._members(root) if m in self.boxes]
        return self.boxes[max(ms, key=lambda m: self.seen.get(m, -1e18))] if ms else None

    def _key_for(self, attr: Attr) -> TrackKey | None:
        if attr.cls:
            return (attr.cls, attr.track)
        # attr without cls: the most recently seen vehicle track with this id
        keys = [k for k in self.seen if k[1] == attr.track]
        if not keys:
            return None
        return max(keys, key=lambda k: self.seen[k])

    # ------------------------------------------------------------------ reads
    def on_attr(self, attr: Attr, ts_ms: int, now: float) -> list[Event]:
        if attr.kind == "vehicle_attr":
            key = self._key_for(attr)
            if key is None:
                return []
            key = self.root(key)
            if (attr.conf or 0) >= (self.vattr.get(key, {}).get("attr_conf") or 0):
                raw = attr.raw or {}
                self.vattr[key] = {k: raw.get(k) for k in ("brand", "color", "seat") if raw.get(k) is not None}
                self.vattr[key]["attr_conf"] = attr.conf
                if key in self.decided:
                    self.decided[key].update(self.vattr[key])
            return []
        if attr.kind != "plate":
            return []
        text = normalize_plate(attr.text)
        conf = 1.0 if attr.conf is None else attr.conf
        if not (5 <= len(text) <= 10) or conf < self.min_text_conf:
            return []
        key = self._key_for(attr)
        if key is None or key[0] not in self.classes:
            return []
        key = self.root(key)
        good = plate_is_good(text)
        area = (attr.raw or {}).get("area")
        w = conf * (1.5 if good else 1.0) * (math.log1p(max(1.0, float(area))) if area else 1.0)
        self.votes.setdefault(key, Counter())[text] += w
        cnt = self.counts.setdefault(key, Counter())
        cnt[text] += 1
        self.reads[key] = self.reads.get(key, 0) + 1
        self._want_shot(key, conf * float(area or 1.0), ts_ms)
        if key not in self.decided:
            c = self.votes[key]
            top, tw = c.most_common(1)[0]
            if good and text == top and cnt[text] >= self.min_agree:
                self._decide(key, text)
            elif self.reads[key] >= self.min_reads and tw * 2 > sum(c.values()):
                self._decide(key, top)
        return self._maybe_fire(key, ts_ms, now)

    def _want_shot(self, key: TrackKey, score: float, ts_ms: int) -> None:
        if not self.takes_shots or key in self.decided and key in self.shots:
            return
        best = self.best_read.get(key)
        if best and (score <= best[0] * 1.15 or ts_ms - best[1] < self.shot_gap_ms):
            return
        if self.shot_n.get(key, 0) >= self.max_shots:
            return
        self.best_read[key] = (score, ts_ms)
        self.shot_n[key] = self.shot_n.get(key, 0) + 1
        self.shot_wanted.append(key)

    def _best(self, key: TrackKey) -> str:
        ranked = self.votes[key].most_common()
        return next((t for t, _ in ranked if plate_is_good(t)), ranked[0][0])  # a valid layout first

    def _decide(self, key: TrackKey, plate: str) -> None:
        entry = self.lists.get(plate) or {}
        lst = entry.get("list") if entry.get("list") in ("white", "black") else None
        c = self.votes.get(key) or Counter()
        total = sum(c.values()) or 1.0
        self.decided[key] = {"plate": plate, "plate_display": format_plate(plate), "list": lst,
                             "owner": entry.get("owner"), "reads": self.reads.get(key, 0),
                             "agreement": round(c.get(plate, 0.0) / total, 3), "valid": plate_is_good(plate),
                             **self.vattr.get(key, {})}
        for m in self._members(key):
            self.labels[m] = format_plate(plate)

    def _alerting(self, d: dict[str, Any]) -> bool:
        if self.alert_on == "blacklist":
            return d["list"] == "black"
        if self.alert_on == "unknown":
            return d["list"] != "white"
        return True

    def _maybe_fire(self, key: TrackKey, ts_ms: int, now: float, *, gone: bool = False) -> list[Event]:
        key = self.root(key)
        d = self.decided.get(key)
        o = self._latest_box(key)
        if d is None or o is None:
            return []
        alerting = self._alerting(d)
        if alerting and d["list"] == "black":
            self.violating.update(self._members(key))
        in_zone = self.was_in_zone.get(key, False) or (not gone and self.in_zone(o))
        if not alerting or (o.held and not gone) or not in_zone or self.track_fired(key):
            return []
        last = self.plate_last.get(d["plate"])
        self.plate_last[d["plate"]] = now
        if last is not None and now - last < self.dedupe_s:
            self._track_last[key] = now  # this plate was just reported (another track of the same vehicle)
            return []
        certain = bool(d["valid"]) and d["agreement"] >= 0.5
        if d["list"] == "black":
            title, sev = f"Xe trong danh sách đen: {d['plate_display']}", "critical"
        elif d["list"] == "white":
            title, sev = f"Xe trong danh sách trắng: {d['plate_display']}", "info"
        elif not certain:  # reads disagree / not a Vietnamese layout: probably one character off
            title, sev = f"Biển số (chưa chắc chắn): {d['plate_display']}", "info"
        else:
            title, sev = f"Biển số: {d['plate_display']}", "info"
        ev = self.make_event(ts_ms, o, title=title, extra=dict(d, certain=certain), label=d["plate_display"])
        ev.image_max_w = self.image_max_w
        self._track_last[key] = now
        ev.severity = str(self.cfg.get("severity") or sev)
        ev.keys = sorted(self._members(key), key=lambda m: -self.seen.get(m, 0.0))
        ev.shot = self.shots.pop(key, None)
        if key in self.shot_plate:
            ev.plate_ts, ev.plate_box, track = self.shot_plate.pop(key)
            ev.keys = [track] + [m for m in ev.keys if m != track]  # the read's own track first
        return [ev]

    # ------------------------------------------------------------------ frames
    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        self._link_tracks(now, objs)
        events: list[Event] = []
        for o in objs:
            r = self.root(o.key)
            if not o.held and self.in_zone(o):
                self.was_in_zone[r] = True
                self.out_frames.pop(r, None)
            elif (self.polygon and not o.held and self.was_in_zone.get(r) and r not in self.decided
                  and self.votes.get(r)):
                n = self.out_frames[r] = self.out_frames.get(r, 0) + 1
                if n >= self.exit_frames:  # left the zone: no more reads will come
                    self._decide(r, self._best(r))
            if r in self.decided:
                events.extend(self._maybe_fire(r, ts_ms, now))
        events.extend(self._decide_lost(ts_ms, now))
        return events

    def _decide_lost(self, ts_ms: int, now: float) -> list[Event]:
        """A vehicle with reads that left the picture without leaving the zone (out of the frame at the zone's edge,
        occluded, lost by the tracker) is decided lost_s after its last box instead of at track GC (10 s later):
        the event comes promptly and its snapshot is still in the track history."""
        events: list[Event] = []
        for r in [r for r in self.votes if r not in self.decided and self.votes[r]]:
            last = max((self.seen.get(m, -1e18) for m in self._members(r)), default=-1e18)
            if now - last >= self.lost_s and self.was_in_zone.get(r, not self.polygon):
                self._decide(r, self._best(r))
                events.extend(self._maybe_fire(r, ts_ms, now, gone=True))
        return events

    def on_track_gone(self, key: TrackKey, ts_ms: int) -> list[Event]:
        r = self.root(key)
        now = ts_ms / 1000.0
        if any(m != key and now - self.seen.get(m, -1e18) <= self.track_gc_s for m in self._members(r)):
            return []  # another track of this vehicle is still alive
        if r in self.decided or not self.votes.get(r):
            return []
        self._decide(r, self._best(r))
        return self._maybe_fire(r, ts_ms, now, gone=True)

    def _gc(self, now: float, ts_ms: int) -> list[Event]:
        events = super()._gc(now, ts_ms)
        live = {self.root(k) for k in self.seen}
        for name in self.VEHICLE_STATE:
            d = getattr(self, name)
            for r in [r for r in d if r not in live]:
                del d[r]
        for r in [r for r in self.members if r not in live]:
            for m in self.members.pop(r):
                self.alias.pop(m, None)
        for r in [r for r in self.shots if r not in live]:
            self.shot_discard.append(self.shots.pop(r))
        if len(self.plate_last) > 256:
            self.plate_last = {p: t for p, t in self.plate_last.items() if now - t < self.dedupe_s}
        return events


def _iou(a: Obj, b: Obj) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    u = a.w * a.h + b.w * b.h - inter
    return inter / u if u > 0 else 0.0
