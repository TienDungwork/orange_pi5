"""v0.5 functions: line_cross per class + wrong way, crowd sustain, staff_absent, watchlist categories,
face_attendance (+ AttendanceStore), unauthorized_person, face crop media."""
import base64
import io
import json
import threading
from datetime import datetime

import numpy as np
from PIL import Image

from aibox_runner.api import ApiError
from aibox_runner.attendance import AttendanceStore, local_day
from aibox_runner.counters import CounterStore
from aibox_runner.events import EventPipeline
from aibox_runner.protocol import Attr, Snap
from aibox_runner.rules import RULE_TYPES, RuleContext, rule_requires
from aibox_runner.rules.counting import CrowdCount, LineCross, StaffAbsent
from aibox_runner.rules.recognition import FaceAttendance, FaceRecognition, UnauthorizedPerson

from conftest import T0, person, run_frames

LINE = [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}]


FULL = [[0, 0], [1, 0], [1, 1], [0, 1]]  # zone functions need a drawn zone; this one is the whole frame


def mk(cls, config, rid=1, ctx=None):
    return cls({"id": rid, "camera_id": 3, "type": cls.type, "config": config}, ctx)


def walk(track, down=True, cls="person", n=6):
    ys = [0.3 + 0.08 * i for i in range(n)]
    return [[person(track, y=y, cls=cls)] for y in (ys if down else ys[::-1])]


# ------------------------------------------------------------------ registry / requires
def test_registry_and_requires():
    assert {"staff_absent", "face_attendance", "unauthorized_person"} <= set(RULE_TYPES)
    face = ["detect:head|detect:person", "face:detect", "face:embed"]  # head detector, else coco6 person boxes
    for t in ("face_attendance", "unauthorized_person", "face_recognition"):
        assert rule_requires({"type": t, "config": {}}) == face
    assert rule_requires({"type": "staff_absent", "config": {}}) == ["detect:person"]
    assert rule_requires({"type": "line_cross", "config": {"classes": ["car", "motorbike"]}}) == [
        "detect:car", "detect:motorbike"]
    assert rule_requires({"type": "line_cross", "config": {}}) == ["detect:person"]


# ------------------------------------------------------------------ line_cross
def test_line_cross_vehicle_classes_counted_per_class():
    store = CounterStore()
    r = mk(LineCross, {"line": LINE, "classes": ["car", "motorbike", "truck"], "cooldown_s": 0,
                       "track_cooldown_s": 0, "rebounce_s": 0})
    r.counters = store
    t = T0
    for k, (cls, down) in enumerate([("car", True), ("car", True), ("motorbike", False), ("person", True),
                                     ("truck", False)]):
        run_frames(r, walk(10 + k, down, cls), start=t)
        t += 1000
    assert r.counts == {"a_to_b": 2, "b_to_a": 2}  # the person is not one of the classes
    assert r.class_counts == {"car": {"a_to_b": 2, "b_to_a": 0}, "motorbike": {"a_to_b": 0, "b_to_a": 1},
                              "truck": {"a_to_b": 0, "b_to_a": 1}}
    items = store.take(include_partial=True)
    by_class: dict = {}
    for it in items:
        for c, v in it["by_class"].items():
            agg = by_class.setdefault(c, {"in": 0, "out": 0})
            agg["in"] += v["in"]
            agg["out"] += v["out"]
    assert by_class == {"car": {"in": 2, "out": 0}, "motorbike": {"in": 0, "out": 1}, "truck": {"in": 0, "out": 1}}
    assert sum(it["in_count"] for it in items) == 2 and sum(it["out_count"] for it in items) == 2


def test_counter_store_by_class_restore_roundtrip():
    sink = []
    store = CounterStore(send=lambda items: (_ for _ in ()).throw(ApiError("down", 503)))
    store.add_cross(7, 3, T0, "a_to_b", "car")
    store.add_cross(7, 3, T0, "b_to_a", "car")
    assert store.flush(include_partial=True) is False  # kept in memory
    store.send = sink.extend
    store.add_cross(7, 3, T0, "a_to_b", "bus")
    assert store.flush(include_partial=True)
    assert len(sink) == 1 and sink[0]["by_class"] == {"bus": {"in": 1, "out": 0}, "car": {"in": 1, "out": 1}}


def test_line_cross_wrong_way():
    r = mk(LineCross, {"line": LINE, "direction": "a_to_b", "wrong_way": True, "classes": ["car"],
                       "cooldown_s": 0, "track_cooldown_s": 0})
    ok = run_frames(r, walk(1, True, "car"))               # allowed direction: counted, no event
    bad = run_frames(r, walk(2, False, "car"), start=T0 + 2000)
    assert ok == [] and len(bad) == 1
    e = bad[0]
    assert e.title == "Đi ngược chiều" and e.severity == "warning" and e.event_type == "line_cross"
    assert e.extra["wrong_way"] is True and e.extra["direction"] == "b_to_a"
    assert e.extra["allowed_direction"] == "a_to_b" and e.extra["object_class"] == "car"
    assert r.counts == {"a_to_b": 1, "b_to_a": 1}
    # wrong_way with direction "both" is meaningless: behaves like a normal line
    r2 = mk(LineCross, {"line": LINE, "wrong_way": True, "cooldown_s": 0, "track_cooldown_s": 0})
    assert not r2.wrong_way and len(run_frames(r2, walk(3, True))) == 1


# ------------------------------------------------------------------ crowd sustain ("tụ tập")
def test_crowd_sustain():
    r = mk(CrowdCount, {"polygon": FULL, "max_count": 2, "sustain_s": 3})
    crowd = [person(i, x=0.2 + 0.1 * i) for i in range(4)]
    assert run_frames(r, [crowd] * 25) == []             # 2.4 s
    assert run_frames(r, [crowd[:2]] * 3, start=T0 + 2500) == []  # a 0.3 s dip (missed detections) ...
    ev = run_frames(r, [crowd] * 3, start=T0 + 2800)             # ... does not restart the sustain timer
    assert len(ev) == 1
    r = mk(CrowdCount, {"polygon": FULL, "max_count": 2, "sustain_s": 3})
    assert run_frames(r, [crowd] * 25) == []
    assert run_frames(r, [crowd[:2]] * 30, start=T0 + 2500) == []  # dispersed for 3 s: timer reset
    assert run_frames(r, [crowd] * 25, start=T0 + 5500) == []
    ev = run_frames(r, [crowd] * 10, start=T0 + 8000)
    assert len(ev) == 1 and ev[0].title.startswith("Tụ tập đông người")
    assert ev[0].extra["count"] == 4 and ev[0].extra["sustain_s"] >= 3
    assert mk(CrowdCount, {"min_duration_s": 4}).min_duration_s == 4  # legacy key still honoured


# ------------------------------------------------------------------ staff_absent
def test_staff_absent_and_return(square):
    r = mk(StaffAbsent, {"polygon": square, "min_people": 1, "absent_s": 10, "present_s": 3})
    there = [person(1)]
    assert run_frames(r, [there] * 20) == []
    assert "Có mặt 1/1" in r.texts[0]
    # gone 8 s, someone walks through for 1 s (not "present" long enough), still gone -> absent after 10 s total
    assert run_frames(r, [[]] * 80, start=T0 + 2000) == []
    assert run_frames(r, [there] * 10, start=T0 + 10_000) == []
    ev = run_frames(r, [[]] * 30, start=T0 + 11_000)
    assert len(ev) == 1
    e = ev[0]
    assert e.event_type == "staff_absent" and e.extra["status"] == "absent" and e.extra["absent_s"] >= 10
    assert e.polygon and e.track is None and e.severity == "warning"
    assert "Vắng" in r.texts[0]
    assert run_frames(r, [[]] * 100, start=T0 + 15_000) == []  # one event per absence
    back = run_frames(r, [there] * 40, start=T0 + 30_000)
    assert len(back) == 1 and back[0].extra["status"] == "returned" and back[0].severity == "info"
    assert 25 <= back[0].extra["absent_s"] <= 30
    assert r.alerted is False and r.absent_since is None


def test_staff_absent_min_people_and_no_return_event():
    r = mk(StaffAbsent, {"polygon": FULL, "min_people": 2, "absent_s": 2, "present_s": 0, "report_return": False})
    ev = run_frames(r, [[person(1)]] * 30)
    assert len(ev) == 1 and ev[0].extra["min_people"] == 2 and ev[0].extra["count"] == 1
    assert run_frames(r, [[person(1), person(2, x=0.3)]] * 5, start=T0 + 4000) == []
    assert r.alerted is False


def test_staff_absent_schedule_restarts_timer(square):
    now = datetime.fromtimestamp(T0 / 1000)
    off_day = (now.weekday() + 1) % 7
    r = mk(StaffAbsent, {"absent_s": 1, "schedule": [{"days": [off_day], "start": "00:00", "end": "23:59"}]})
    assert run_frames(r, [[]] * 30) == []


# ------------------------------------------------------------------ faces
def _unit(seed, dim=8):
    v = np.random.default_rng(seed).normal(size=dim)
    return v / np.linalg.norm(v)


def _ctx():
    return RuleContext(employees=[
        {"id": 11, "name": "Nguyễn Văn A", "code": "NV01", "department": "Kho", "category": "staff",
         "embeddings": [_unit(1).tolist()]},
        {"id": 12, "name": "Trần Thị B", "code": "NV02", "department": "Kế toán", "category": "staff",
         "embeddings": [_unit(2).tolist()]},
        {"id": 13, "name": "Khách C", "code": "VIP1", "department": None, "category": "vip",
         "embeddings": [_unit(3).tolist()]},
        {"id": 14, "name": "Đối tượng D", "code": "BL1", "department": None, "category": "blacklist",
         "embeddings": [_unit(4).tolist()]},
    ])


def _face(track, vec, ts=T0):
    return Attr(cam="3", track=track, kind="face_emb", vec=list(map(float, vec)), q=0.9, ts=ts)


def vote(rule, track, vec, n=3, ts=T0):
    ev = []
    for i in range(n):
        ev += rule.attr(_face(track, vec, ts + i), ts + i)
    return ev


def test_face_recognition_watchlist():
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "stranger", "min_votes": 2}, ctx=_ctx())
    run_frames(r, [[person(1), person(2, x=0.3), person(3, x=0.7)]])
    assert vote(r, 1, _unit(1)) == []  # staff, alert_on stranger
    ev = vote(r, 2, _unit(4))            # blacklist ALWAYS alerts
    assert len(ev) == 1 and ev[0].severity == "critical" and ev[0].title == "Danh sách đen: Đối tượng D"
    assert ev[0].extra["category"] == "blacklist" and ev[0].crop is True
    assert vote(r, 3, _unit(3)) == []  # vip not alerted with alert_on=stranger
    rv = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "vip", "min_votes": 2}, ctx=_ctx())
    run_frames(rv, [[person(1), person(3, x=0.7)]])
    assert vote(rv, 1, _unit(1)) == []
    ev = vote(rv, 3, _unit(3))
    assert len(ev) == 1 and ev[0].severity == "info" and ev[0].title == "Khách VIP: Khách C"
    rk = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "blacklist", "min_votes": 2}, ctx=_ctx())
    run_frames(rk, [[person(1), person(2, x=0.3)]])
    assert vote(rk, 1, _unit(1)) == [] and len(vote(rk, 2, _unit(4))) == 1


def test_face_attendance_checkin_once_per_day_and_checkout(tmp_path):
    store = AttendanceStore(tmp_path)
    r = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 2, "mode": "both"}, ctx=_ctx())
    r.attendance = store
    run_frames(r, [[person(1)]])
    ev = vote(r, 1, _unit(1))
    assert len(ev) == 1
    e = ev[0]
    assert e.event_type == "attendance" and e.title == "Điểm danh vào: Nguyễn Văn A" and e.crop
    assert e.extra["kind"] == "check_in" and e.extra["employee_id"] == 11
    rec = store.records[f"11|{local_day(T0)}"]
    # one clear vote at high similarity decides at once (fast path), so the check-in is the first vote
    assert rec["first_seen"] == T0 and rec["counts"] == {"3": 1}
    assert rec["first_event_id"] == f"r1-cam3-t1-{T0}"
    # still visible later: check-out time follows (every touch_every_s), no new count
    run_frames(r, [[person(1)]] * 3, start=T0 + 60_000)
    assert rec["last_seen"] >= T0 + 60_000 and rec["counts"] == {"3": 1}
    # same employee on a new track later today: counted, no second check-in event
    run_frames(r, [[person(5)]], start=T0 + 120_000)
    assert vote(r, 5, _unit(1), ts=T0 + 120_000) == []
    assert rec["counts"] == {"3": 2} and rec["first_seen"] == T0
    # vip ignored; blacklist -> critical event, not recorded
    run_frames(r, [[person(7), person(8, x=0.3)]], start=T0 + 130_000)
    assert vote(r, 7, _unit(3), ts=T0 + 130_000) == []
    bl = vote(r, 8, _unit(4), ts=T0 + 130_000)
    assert len(bl) == 1 and bl[0].severity == "critical" and bl[0].extra["kind"] == "blacklist"
    assert set(store.records) == {f"11|{local_day(T0)}"}


def test_face_attendance_modes_and_polygon(square):
    store = AttendanceStore()
    out = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 1, "mode": "check_out", "sighting_event": False}, rid=2, ctx=_ctx())
    out.attendance = store
    run_frames(out, [[person(1)]])
    assert vote(out, 1, _unit(2), n=1) == []  # check-out camera: never a check-in event
    rec = store.records[f"12|{local_day(T0)}"]
    assert rec["first_seen"] is None and rec["last_seen"] == T0
    inn = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 1, "mode": "check_in", "polygon": square,
                              "checkin_event": True, "sighting_event": False}, rid=3, ctx=_ctx())
    inn.camera_id = "4"
    inn.attendance = store
    run_frames(inn, [[person(9, x=0.05)]], start=T0 + 1000)
    assert vote(inn, 9, _unit(2), n=1, ts=T0 + 1000) == []  # outside the zone: wait
    ev = run_frames(inn, [[person(9, x=0.5)]], start=T0 + 2000)
    assert len(ev) == 1 and rec["first_seen"] == T0 + 2000 and rec["first_camera_id"] == 4
    assert rec["last_camera_id"] == 3 and rec["counts"] == {"3": 1, "4": 1}
    quiet = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 1, "checkin_event": False, "sighting_event": False}, rid=4, ctx=_ctx())
    run_frames(quiet, [[person(1)]])
    assert vote(quiet, 1, _unit(1), n=1) == [] and quiet.attendance.checked_in(11, T0)


def test_attendance_store_flush_resend_and_persist(tmp_path):
    calls = []
    fail = {"exc": ApiError("down", 503)}

    def send(items):
        if fail["exc"]:
            raise fail["exc"]
        calls.append(json.loads(json.dumps(items)))

    s = AttendanceStore(tmp_path, send=send)
    assert s.sight(11, 3, T0, "both", rule_id=5) is True
    assert s.sight(11, 3, T0 + 5000, "both") is False
    assert s.flush() is False and s.dirty  # API down: kept dirty, persisted
    s2 = AttendanceStore(tmp_path, send=send)  # runner restart
    assert s2.dirty == {f"11|{local_day(T0)}"}
    fail["exc"] = None
    assert s2.flush() is True and not s2.dirty
    it = calls[-1][0]
    assert it["employee_id"] == 11 and it["date"] == local_day(T0) and it["counts"] == {"3": 2}
    assert it["first_seen"].endswith("Z") and it["last_seen"] > it["first_seen"] and it["rule_id"] == 5
    assert s2.flush() is True and len(calls) == 1  # nothing new
    # 4xx: dropped from the dirty set (resending the same body cannot succeed)
    s2.sight(12, 3, T0, "both")
    fail["exc"] = ApiError("bad", 422)
    s2.flush()
    assert not s2.dirty


def test_unauthorized_person(square):
    cfg = {"similarity": 0.6, "min_votes": 2, "polygon": square, "allowed_departments": ["Kho"],
           "unknown_timeout_s": 3, "cooldown_s": 0, "min_stranger_votes": 2, "min_stranger_span_s": 0}
    r = mk(UnauthorizedPerson, cfg, ctx=_ctx())
    tracks = [person(1, x=0.3), person(2, x=0.4), person(3, x=0.5), person(4, x=0.6), person(5, x=0.7),
              person(6, x=0.05)]
    run_frames(r, [tracks])
    assert vote(r, 1, _unit(1)) == []                          # Kho: allowed
    ev = vote(r, 2, _unit(2))                                  # Kế toán: not allowed
    assert len(ev) == 1 and ev[0].extra["reason"] == "not_allowed" and ev[0].event_type == "unauthorized"
    assert ev[0].title == "Không được phép vào vùng: Trần Thị B" and ev[0].crop
    assert vote(r, 3, _unit(3)) == []                          # vip allowed (allow_vip default)
    bl = vote(r, 4, _unit(4))
    assert len(bl) == 1 and bl[0].severity == "critical" and bl[0].extra["reason"] == "blacklist"
    st = vote(r, 5, _unit(77))
    assert len(st) == 1 and st[0].extra["reason"] == "stranger" and st[0].title == "Người lạ vào vùng cấm"
    assert vote(r, 6, _unit(78)) == []                         # stranger outside the zone
    assert vote(r, 2, _unit(2), ts=T0 + 10) == []             # one event per track
    # no face decision for 3 s inside the zone -> "unknown"
    unk = run_frames(r, [[person(9, x=0.5)]] * 40, start=T0 + 1000)
    assert len(unk) == 1 and unk[0].extra["reason"] == "unknown" and unk[0].extra["dwell_s"] >= 3
    r2 = mk(UnauthorizedPerson, {"min_stranger_votes": 3, "min_stranger_span_s": 0, **cfg, "alert_unknown": False}, ctx=_ctx())
    assert run_frames(r2, [[person(9, x=0.5)]] * 60) == []


def test_unauthorized_allowed_ids_and_empty_lists(square):
    r = mk(UnauthorizedPerson, {"polygon": FULL, "similarity": 0.6, "min_votes": 1, "allowed_employees": [12], "cooldown_s": 0},
           ctx=_ctx())
    run_frames(r, [[person(1), person(2, x=0.3)]])
    assert vote(r, 2, _unit(2), n=1) == []
    assert len(vote(r, 1, _unit(1), n=1)) == 1
    everyone = mk(UnauthorizedPerson, {"polygon": FULL, "similarity": 0.6, "min_votes": 1, "allow_vip": False}, ctx=_ctx())
    run_frames(everyone, [[person(1), person(3, x=0.3)]])
    assert vote(everyone, 1, _unit(1), n=1) == []  # empty lists: every registered person allowed ...
    assert len(vote(everyone, 3, _unit(3), n=1)) == 1  # ... except VIPs when allow_vip is off


# ------------------------------------------------------------------ face crop media
class FakeEngine:
    def __init__(self, path):
        self.path = path

    def send_snap(self, cam, req):
        return threading.Event()

    def wait_snap(self, req, timeout):
        Image.new("RGB", (1280, 720), (10, 20, 30)).save(self.path, "JPEG")
        return Snap(req=req, ok=True, path=str(self.path))


def test_face_event_has_crop_media(tmp_path):
    sent = []
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "all", "min_votes": 1}, ctx=_ctx())
    run_frames(r, [[person(1, w=0.1, h=0.4)]])
    ev = vote(r, 1, _unit(1), n=1)[0]
    pipe = EventPipeline(tmp_path / "spool", engine=FakeEngine(tmp_path / "snap.jpg"),
                         camera_info=lambda c: {"code": "c3"}, send=sent.append, stop_event=threading.Event())
    path = pipe.build(ev, "ev-x")
    assert path.with_suffix(".crop.jpg").exists()
    assert pipe.upload_pending() and len(sent) == 1
    media = sent[0]["media"]
    assert media[0]["label"] == "face_crop" and media[0]["media_type"] == "crop"
    crop = Image.open(io.BytesIO(base64.b64decode(media[0]["content_base64"])))
    assert max(crop.size) <= 256
    assert not list(pipe.pending.iterdir())
    assert len(list((tmp_path / "spool" / "sent").glob("*.crop.jpg"))) == 1


def test_face_attendance_sighting_events_with_cooldown(tmp_path):
    store = AttendanceStore(tmp_path)
    r = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 2, "sighting_cooldown_min": 10}, ctx=_ctx())
    r.attendance = store
    run_frames(r, [[person(1)]])
    first = vote(r, 1, _unit(1))
    assert [e.extra["kind"] for e in first] == ["check_in"]
    # same person, new track 2 minutes later: inside the 10 min cooldown -> no event
    run_frames(r, [[person(2)]], start=T0 + 120_000)
    assert vote(r, 2, _unit(1), ts=T0 + 120_000) == []
    # 11 minutes after the check-in: a sighting event
    run_frames(r, [[person(3)]], start=T0 + 660_000)
    ev = vote(r, 3, _unit(1), ts=T0 + 660_000)
    assert [e.extra["kind"] for e in ev] == ["sighting"] and ev[0].title == "Nhận diện: Nguyễn Văn A" and ev[0].crop
    # a second camera's rule has its own cooldown; already checked in today -> sighting right away
    r2 = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 2}, rid=7, ctx=_ctx())
    r2.camera_id = "9"
    r2.attendance = store
    run_frames(r2, [[person(4)]], start=T0 + 700_000)
    assert [e.extra["kind"] for e in vote(r2, 4, _unit(1), ts=T0 + 700_000)] == ["sighting"]
    # sighting_event off -> only the daily check-in
    r3 = mk(FaceAttendance, {"similarity": 0.6, "min_votes": 2, "sighting_event": False}, rid=8, ctx=_ctx())
    r3.attendance = store
    run_frames(r3, [[person(5)]], start=T0 + 800_000)
    assert vote(r3, 5, _unit(1), ts=T0 + 800_000) == []


def test_zone_functions_idle_until_a_zone_is_drawn():
    """Đếm người, xe trong vùng, lảng vảng, đỗ xe, vắng mặt, người lạ, vùng cấm: no polygon = not set up -> no events,
    no red boxes, no texts; never the whole frame."""
    from aibox_runner.rules.counting import CrowdCount, StaffAbsent
    from aibox_runner.rules.recognition import UnauthorizedPerson
    from aibox_runner.rules.zone import IllegalParking, Intrusion, Loitering, VehicleDetect
    crowd = [[person(i, x=0.1 * i) for i in range(1, 6)]] * 60
    cars = [[person(1, cls="car", w=0.2, h=0.15)]] * 60
    for cls, frames in ((CrowdCount, crowd), (Intrusion, crowd), (Loitering, crowd), (StaffAbsent, [[]] * 60),
                        (VehicleDetect, cars), (IllegalParking, cars), (UnauthorizedPerson, crowd)):
        r = mk(cls, {"max_count": 1, "dwell_s": 0, "absent_s": 1, "min_duration_s": 0, "cooldown_s": 0})
        assert r.zone_required, cls
        assert run_frames(r, frames) == [], cls
        assert not r.violating and not r.texts, cls
        assert run_frames(mk(cls, {"polygon": FULL, "max_count": 1, "dwell_s": 1, "absent_s": 1, "min_duration_s": 0,
                                   "cooldown_s": 0}), frames) or cls in (UnauthorizedPerson, IllegalParking), cls
