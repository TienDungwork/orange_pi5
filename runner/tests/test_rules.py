from datetime import datetime

import numpy as np

from aibox_runner.protocol import Attr
from aibox_runner.rules import RULE_TYPES, CameraRules, RuleContext, Schedule, build_rule, format_plate, normalize_plate
from aibox_runner.rules.counting import CrowdCount, FireSmoke, LineCross
from aibox_runner.rules.recognition import FaceRecognition, PlateRecognition
from aibox_runner.rules.zone import IllegalParking, Intrusion, Loitering, VehicleDetect

from conftest import T0, person, run_frames


def mk(cls, config, rid=1, ctx=None):
    return cls({"id": rid, "camera_id": 3, "type": cls.type, "config": config}, ctx)


def test_event_type_from_api_and_catalog_defaults(square):
    r = Intrusion({"id": 1, "camera_id": 3, "type": "intrusion", "event_type": "intrusion_v2", "config": {}})
    assert r.event_type == "intrusion_v2" and r.dwell_s == 1.0
    assert mk(LineCross, {}).severity == "info" and mk(LineCross, {}).cooldown_s == 5
    assert mk(FireSmoke, {}).cooldown_s == 60 and mk(IllegalParking, {}).dwell_s == 300
    assert mk(FaceRecognition, {}).similarity == 0.5 and mk(PlateRecognition, {}).alert_on == "blacklist"


def test_registry_has_all_types():
    assert set(RULE_TYPES) == {"intrusion", "crowd_count", "line_cross", "loitering", "vehicle_detect",
                               "illegal_parking", "face_recognition", "plate_recognition", "fire_smoke",
                               "staff_absent", "face_attendance", "unauthorized_person", "vehicle_access", "speed",
                               "parking_occupancy", "queue", "person_down", "tailgating", "heatmap"}
    assert build_rule({"id": 9, "camera_id": 1, "type": "nope", "config": {}}, RuleContext()) is None


# ------------------------------------------------------------------ intrusion
def test_intrusion_fires_once_inside_polygon(square):
    r = mk(Intrusion, {"polygon": square, "confidence": 0.5})
    frames = [[person(1, x=0.1, y=0.5)]] * 3 + [[person(1, x=0.5, y=0.5)]] * 20
    ev = run_frames(r, frames)
    assert len(ev) == 1
    e = ev[0]
    assert (e.event_type, e.track, e.cls, e.title) == ("intrusion", 1, "person", "Xâm nhập vùng cấm")
    assert e.polygon and e.bbox["w"] > 0
    assert ("person", 1) in r.violating


def test_intrusion_ignores_held_low_conf_and_other_classes(square):
    r = mk(Intrusion, {"polygon": square, "confidence": 0.5})
    frames = [[person(1, held=True), person(2, conf=0.3), person(3, cls="car")]] * 10
    assert run_frames(r, frames) == []


def test_intrusion_min_duration_and_hysteresis(square):
    r = mk(Intrusion, {"polygon": square, "min_duration_s": 2})
    # confidence dips below threshold for a few frames: track stays a candidate (hysteresis)
    frames = [[person(1, conf=0.9 if i % 4 else 0.3)] for i in range(15)]
    assert run_frames(r, frames) == []  # 1.4 s < 2 s
    ev = run_frames(r, [[person(1)]] * 10, start=T0 + 1500)
    assert len(ev) == 1 and ev[0].extra["dwell_s"] >= 2


def test_cooldowns(square):
    r = mk(Intrusion, {"polygon": square, "cooldown_s": 5, "min_duration_s": 0, "notify": True})
    ev = run_frames(r, [[person(1), person(2)]] * 3)
    # per object: both intruders get their event; the cooldown only spaces out the notifications
    assert [(e.track, e.notify) for e in ev] == [(1, True), (2, False)]
    ev = run_frames(r, [[person(1), person(2)]], start=T0 + 6000)
    assert ev == []  # each track is in its per-track cooldown (300 s)
    ev = run_frames(r, [[person(1)]], start=T0 + 12000)
    assert ev == []
    ev = run_frames(r, [[person(1)]], start=T0 + 400_000)
    assert len(ev) == 1


def test_schedule():
    s = Schedule([{"days": [0, 1, 2, 3, 4], "start": "08:00", "end": "17:30"}])
    assert s.active(datetime(2026, 10, 12, 9, 0))      # Monday
    assert not s.active(datetime(2026, 10, 12, 18, 0))
    assert not s.active(datetime(2026, 10, 18, 9, 0))  # Sunday (6)
    night = Schedule([{"days": [4], "start": "22:00", "end": "06:00"}])
    assert night.active(datetime(2026, 10, 16, 23, 0))  # Friday night
    assert night.active(datetime(2026, 10, 17, 5, 0))   # Saturday early morning
    assert not night.active(datetime(2026, 10, 17, 23, 0))
    assert Schedule([]).active(datetime(2026, 1, 1))


def test_schedule_gates_rule(square):
    now = datetime.fromtimestamp(T0 / 1000)
    off_day = (now.weekday() + 1) % 7
    r = mk(Intrusion, {"polygon": square, "schedule": [{"days": [off_day], "start": "00:00", "end": "23:59"}]})
    assert run_frames(r, [[person(1)]] * 5) == []


# ------------------------------------------------------------------ crowd
def test_crowd_count(square):
    r = mk(CrowdCount, {"polygon": square, "max_count": 2, "cooldown_s": 30})
    assert run_frames(r, [[person(i, x=0.3 + 0.1 * i) for i in range(2)]] * 5) == []
    ev = run_frames(r, [[person(i, x=0.3 + 0.1 * i) for i in range(4)] + [person(9, x=0.05)]] * 5, start=T0 + 1000)
    assert len(ev) == 1
    assert ev[0].extra == {"count": 4, "max_count": 2} and ev[0].event_type == "crowd" and ev[0].track is None
    assert ev[0].bbox is not None and len(r.violating) == 4
    assert "4/2" in r.texts[0]


# ------------------------------------------------------------------ line cross
def test_line_cross_direction_and_counts():
    line = [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}]
    r = mk(LineCross, {"line": line, "direction": "a_to_b", "cooldown_s": 0, "track_cooldown_s": 0})
    down = [[person(1, y=0.3 + 0.05 * i)] for i in range(10)]   # top -> bottom = a_to_b
    up = [[person(2, y=0.8 - 0.05 * i)] for i in range(10)]     # bottom -> top = b_to_a
    ev = run_frames(r, down) + run_frames(r, up, start=T0 + 2000)
    assert [e.track for e in ev] == [1]
    assert ev[0].extra["direction"] == "a_to_b"
    assert r.counts == {"a_to_b": 1, "b_to_a": 1}
    assert ev[0].line is not None


def test_line_cross_both_and_on_line_point():
    r = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0})
    ev = run_frames(r, [[person(1, y=0.45)]] * 2 + [[person(1, y=0.5)]] + [[person(1, y=0.55)]] * 2)
    assert len(ev) == 1  # stopping exactly on the line still counts once


def test_line_cross_ignores_jitter_around_the_line():
    """A box straddling the line (box centre jittering +-1 % around it) must not produce crossings."""
    r = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0})
    frames = [[person(1, y=0.45)]] * 3 + [[person(1, y=0.5 + (0.01 if i % 2 else -0.01))] for i in range(40)]
    assert run_frames(r, frames) == [] and r.counts == {"a_to_b": 0, "b_to_a": 0}


def test_line_cross_needs_settled_side_and_no_immediate_bounce():
    r = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0, "track_cooldown_s": 0})
    # one frame on the other side is not enough (settle 2 frames)
    assert run_frames(r, [[person(1, y=0.4)]] * 2 + [[person(1, y=0.6)]] + [[person(1, y=0.4)]] * 2) == []
    # crossing then bouncing straight back within rebounce_s counts once
    r2 = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0, "track_cooldown_s": 0})
    ev = run_frames(r2, [[person(2, y=0.4)]] * 2 + [[person(2, y=0.6)]] * 2 + [[person(2, y=0.4)]] * 2)
    assert len(ev) == 1 and r2.counts == {"a_to_b": 1, "b_to_a": 0}


def test_line_cross_fires_two_frames_after_a_slow_walker_crosses():
    """A slow walker (0.4 % of the frame per frame) is counted 2 frames after the box centre passes the line, not once they
    are a whole dead band (2 %) beyond it."""
    r = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0, "track_cooldown_s": 0})
    ys = [0.47 + 0.004 * i for i in range(20)]           # 0.47 -> 0.546
    hit = None
    for i, y in enumerate(ys):
        if run_frames(r, [[person(1, y=y)]], start=T0 + i * 66):
            hit = i
    first_past = next(i for i, y in enumerate(ys) if y - 0.5 >= 0.006)
    assert hit == first_past + 1 and r.counts == {"a_to_b": 1, "b_to_a": 0}


def test_line_cross_standing_on_the_line_counts_once():
    """Walks onto the line and stands there with the box centre jittering just past it: one crossing, not one every
    rebounce_s — the track must be clearly on a side again before it can cross again."""
    r = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0, "track_cooldown_s": 0, "rebounce_s": 0})
    frames = [[person(1, y=0.45)]] * 3 + [[person(1, y=0.5 + (0.008 if (i // 3) % 2 else -0.008))] for i in range(60)]
    run_frames(r, frames)
    assert sum(r.counts.values()) <= 1


def test_line_cross_uses_the_unsmoothed_box_centre():
    """Engine cx/cy (tracker box centre) wins over the displayed (smoothed, trailing) box."""
    r = mk(LineCross, {"line": [[0, 0.5], [1, 0.5]], "cooldown_s": 0, "track_cooldown_s": 0})
    def o(fy):
        p = person(1, y=0.3)          # displayed box stays above the line (smoothing lag)
        p.cx, p.cy = 0.5, fy
        return [p]
    ev = run_frames(r, [o(0.45)] * 2 + [o(0.52)] * 2)
    assert len(ev) == 1


def test_zone_and_line_use_the_box_centre_not_the_feet():
    """Product rule: a zone holds an object whose bbox centre is inside; a line counts when the centre crosses."""
    from aibox_runner.protocol import Obj
    zone = [[0, 0.6], [1, 0.6], [1, 1], [0, 1]]           # lower part of the frame
    feet_in = Obj(x=0.45, y=0.3, w=0.1, h=0.4, cls="person", conf=0.9, track=1)   # centre y 0.5, feet y 0.7
    assert run_frames(mk(Intrusion, {"polygon": zone}), [[feet_in]] * 30) == []
    centre_in = Obj(x=0.45, y=0.5, w=0.1, h=0.4, cls="person", conf=0.9, track=2)  # centre y 0.7
    assert len(run_frames(mk(Intrusion, {"polygon": zone}), [[centre_in]] * 30)) == 1
    lc = mk(LineCross, {"line": [[0, 0.6], [1, 0.6]], "cooldown_s": 0, "track_cooldown_s": 0})
    walk = [[Obj(x=0.45, y=0.2 + 0.02 * i, w=0.1, h=0.4, cls="person", conf=0.9, track=3)] for i in range(30)]
    hit = next(i for i in range(30) if run_frames(lc, [walk[i]], start=T0 + i * 100))
    assert 0.6 < 0.2 + 0.02 * hit + 0.2 < 0.66          # fired when the centre (not the feet) was just past the line


# ------------------------------------------------------------------ loitering
def test_loitering_with_brief_exit(square):
    r = mk(Loitering, {"polygon": square, "dwell_s": 3})
    frames = [[person(1)]] * 20 + [[person(1, x=0.1)]] * 3 + [[person(1)]] * 15  # 0.3 s outside < 5 s grace
    ev = run_frames(r, frames)
    assert len(ev) == 1 and ev[0].event_type == "loitering" and ev[0].extra["dwell_s"] >= 3


def test_loitering_resets_after_leaving(square):
    r = mk(Loitering, {"polygon": square, "dwell_s": 3})
    frames = [[person(1)]] * 20 + [[person(1, x=0.1)]] * 60 + [[person(1)]] * 20
    assert run_frames(r, frames) == []


# ------------------------------------------------------------------ vehicles
def test_vehicle_detect_classes(square):
    r = mk(VehicleDetect, {"polygon": square, "classes": ["car", "truck"]})
    ev = run_frames(r, [[person(1, cls="motorbike"), person(2, cls="truck", w=0.2, h=0.15)]])
    assert [(e.cls, e.event_type) for e in ev] == [("truck", "vehicle")]
    assert set(r.requires()) == {"detect:car", "detect:truck"}


def test_illegal_parking_stationary(square):
    r = mk(IllegalParking, {"polygon": square, "dwell_s": 5, "max_move": 0.03})
    moving = [[person(7, cls="car", x=0.3 + 0.02 * i, w=0.2, h=0.15)] for i in range(10)]
    assert run_frames(r, moving) == []
    parked = [[person(7, cls="car", x=0.5, w=0.2, h=0.15)]] * 60
    ev = run_frames(r, parked, start=T0 + 1000)
    assert len(ev) == 1 and ev[0].event_type == "illegal_parking" and ev[0].extra["dwell_s"] >= 5


# ------------------------------------------------------------------ fire / smoke
def test_fire_smoke_detections_within_window():
    r = mk(FireSmoke, {"min_frames": 3, "confidence": 0.5, "window_s": 3})
    f = person(1, cls="fire", conf=0.8)
    s = person(2, cls="smoke", conf=0.8)
    # isolated detections further apart than the window never add up
    assert run_frames(r, [[f]] + [[]] * 39 + [[f]] + [[]] * 39 + [[f]], fps=10) == []
    # the detector runs at 2 fps on a 10 fps camera: one frame in five has boxes -> 3 hits within 1 s
    ev = run_frames(r, ([[f, s]] + [[]] * 4) * 3, start=T0 + 20_000, fps=10)
    assert len(ev) == 1 and ev[0].event_type == "fire_smoke" and ev[0].severity == "critical"
    assert ev[0].cls == "fire" and ev[0].title == "Phát hiện cháy" and ev[0].extra["kinds"] == ["fire", "smoke"]
    assert ev[0].extra["frames"] == 3
    assert r.requires() == ["detect:fire", "detect:smoke"]


# ------------------------------------------------------------------ faces
def _unit(seed, dim=8):
    v = np.random.default_rng(seed).normal(size=dim)
    return v / np.linalg.norm(v)


def _ctx():
    return RuleContext(employees=[
        {"id": 11, "name": "Nguyễn Văn A", "code": "NV01", "embeddings": [_unit(1).tolist()]},
        {"id": 12, "name": "Trần Thị B", "code": "NV02", "embeddings": [_unit(2).tolist(), _unit(3).tolist()]},
    ])


def _face(track, vec, ts=T0):
    return Attr(cam="3", track=track, kind="face_emb", vec=list(map(float, vec)), q=0.9, ts=ts)


def test_face_known_vote_and_label():
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "known", "min_votes": 3}, ctx=_ctx())
    run_frames(r, [[person(4)]])
    noisy = _unit(3) + 0.05 * _unit(99)
    ev = []
    for i in range(3):
        ev += r.attr(_face(4, noisy, T0 + 100 * i), T0 + 100 * i)
    assert len(ev) == 1
    e = ev[0]
    assert e.event_type == "face" and e.extra["status"] == "known" and e.extra["employee_id"] == 12
    assert e.extra["name"] == "Trần Thị B" and e.label == "Trần Thị B" and e.extra["similarity"] > 0.6
    cr = CameraRules("3", [r])
    assert cr.label_for(person(4)) == "Trần Thị B"


def test_face_stranger_alert_and_known_ignored():
    r = mk(FaceRecognition, {"min_stranger_votes": 3, "min_stranger_span_s": 0, "similarity": 0.6, "alert_on": "stranger", "min_votes": 2}, ctx=_ctx())
    run_frames(r, [[person(1), person(2)]])
    ev = []
    for i in range(3):
        ev += r.attr(_face(1, _unit(50 + i)), T0 + i)   # unknown faces
        ev += r.attr(_face(2, _unit(1)), T0 + i)         # employee A
    assert [e.track for e in ev] == [1]
    assert ev[0].extra["status"] == "stranger" and ev[0].title == "Phát hiện người lạ"
    assert r.labels[("person", 2)] == "Nguyễn Văn A"


def test_face_polygon_gates_until_inside(square):
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "all", "min_votes": 1, "polygon": square}, ctx=_ctx())
    run_frames(r, [[person(1, x=0.05)]])
    assert r.attr(_face(1, _unit(1)), T0) == []          # decided but outside the zone
    ev = run_frames(r, [[person(1, x=0.5)]], start=T0 + 500)
    assert len(ev) == 1 and ev[0].extra["status"] == "known"


# ------------------------------------------------------------------ plates
def test_plate_normalize_format():
    assert normalize_plate("30A-123.45") == "30A12345"
    assert normalize_plate(" 51g 999.99 ") == "51G99999"
    assert format_plate("30A12345") == "30A-123.45"
    assert format_plate("30A1234") == "30A-1234"
    assert format_plate("29X112345") == "29X1-123.45"


def _plate(track, text, conf=0.9, cls="car"):
    return Attr(cam="3", track=track, kind="plate", text=text, conf=conf, cls=cls)


def test_plate_majority_vote_blacklist():
    ctx = RuleContext(plates=[{"plate": "30A-123.45", "list": "black", "owner": "X"},
                              {"plate": "51G99999", "list": "white", "owner": "Y"}])
    r = mk(PlateRecognition, {"alert_on": "blacklist", "min_reads": 3}, ctx=ctx)
    run_frames(r, [[person(8, cls="car", w=0.2, h=0.15), person(9, cls="car", x=0.3, w=0.2, h=0.15)]])
    ev = []
    for text in ("30A12345", "30A12845", "30A-123.45", "30A12345"):
        ev += r.attr(_plate(8, text), T0 + 10)
    for _ in range(3):
        ev += r.attr(_plate(9, "51G99999"), T0 + 10)
    assert len(ev) == 1
    e = ev[0]
    assert e.event_type == "plate" and e.severity == "critical" and e.track == 8
    assert e.extra["plate"] == "30A12345" and e.extra["list"] == "black" and e.extra["owner"] == "X"
    assert e.label == "30A-123.45" and r.labels[("car", 9)] == "51G-999.99"
    assert ("car", 8) in r.violating
    assert set(r.requires()) >= {"plate:detect", "plate:read", "detect:car"}


def test_plate_unknown_and_attr_without_cls():
    ctx = RuleContext(plates=[{"plate": "51G99999", "list": "white"}])
    r = mk(PlateRecognition, {"alert_on": "unknown", "min_reads": 2}, ctx=ctx)
    run_frames(r, [[person(1, cls="truck", w=0.2), person(2, cls="car", x=0.3, w=0.2)]])
    ev = []
    for _ in range(2):
        ev += r.attr(_plate(1, "29C11111", cls=None), T0)
        ev += r.attr(_plate(2, "51G99999", cls=None), T0)
    assert [(e.cls, e.extra["plate"]) for e in ev] == [("truck", "29C11111")]
    assert r.attr(_plate(1, "29", cls=None), T0) == []  # too short, ignored


def test_plate_decided_when_track_gone():
    r = mk(PlateRecognition, {"min_reads": 5, "alert_on": "all"}, ctx=RuleContext())
    run_frames(r, [[person(3, cls="car", w=0.2)]])
    assert r.attr(_plate(3, "30A12345"), T0) == []
    ev = run_frames(r, [[]] * 3, start=T0 + 11_000)  # > track_gc_s later
    assert len(ev) == 1 and ev[0].extra["plate"] == "30A12345"


def test_plate_early_two_valid_reads_and_vehicle_attrs():
    r = mk(PlateRecognition, {"alert_on": "all", "min_reads": 5}, ctx=RuleContext())
    run_frames(r, [[person(4, cls="car", w=0.2, h=0.15)]])
    va = Attr(cam="3", track=4, kind="vehicle_attr", cls="car", conf=0.8,
              raw={"brand": "Toyota", "color": "light", "seat": "5_seat"})
    assert r.attr(va, T0) == []
    ev = r.attr(_plate(4, "51A80595", conf=0.7), T0)
    ev += r.attr(_plate(4, "51A8O595", conf=0.9), T0)   # invalid layout (letter O): does not count as agreement
    assert ev == []
    ev += r.attr(_plate(4, "51A80595", conf=0.6), T0)   # 2nd identical valid read -> decided before min_reads
    assert len(ev) == 1 and ev[0].extra["plate"] == "51A80595" and ev[0].extra["valid"] is True
    assert ev[0].extra["brand"] == "Toyota" and ev[0].extra["color"] == "light" and ev[0].extra["seat"] == "5_seat"


def test_plate_track_gone_prefers_valid_text():
    r = mk(PlateRecognition, {"min_reads": 9, "alert_on": "all"}, ctx=RuleContext())
    run_frames(r, [[person(5, cls="car", w=0.2)]])
    r.attr(_plate(5, "51A8O59", conf=0.95), T0)   # heavier but not a valid layout
    r.attr(_plate(5, "51A80595", conf=0.4), T0)
    ev = run_frames(r, [[]] * 3, start=T0 + 11_000)
    assert len(ev) == 1 and ev[0].extra["plate"] == "51A80595"


def test_plate_zone_reads_only_vehicles_inside(square):
    """Detection / tracking stay whole-frame; with a zone only vehicles whose box centre is inside get plate reads
    (crop_only to the engine), and a decided plate stops being read."""
    from aibox_runner.protocol import Boxes
    from aibox_runner.rules.traffic import SpeedZone, VehicleAccess
    r = mk(PlateRecognition, {"alert_on": "all", "polygon": square}, ctx=RuleContext())
    cr = CameraRules("3", [r])
    inside, outside, bike = person(1, cls="car", w=0.2), person(2, cls="car", x=0.9, w=0.1), person(3, cls="motorbike")
    cr.on_boxes(Boxes(cam="3", ts=T0, w=1920, h=1080, objs=[inside, outside, bike]))
    assert cr.crop_only([inside, outside, bike]) == {"car": [1], "motorbike": [3], "bus": [], "truck": []}
    for _ in range(2):
        cr.on_attr(_plate(1, "30A12345"))
    assert ("car", 1) in r.decided
    assert cr.crop_only([inside, outside, bike])["car"] == []          # decided: no more reads
    # no zone = every vehicle; a whole-frame reader on the same camera lifts the restriction for its classes
    assert CameraRules("3", [mk(PlateRecognition, {})]).crop_only([inside]) == dict.fromkeys(("car", "motorbike", "bus", "truck"))
    va = mk(VehicleAccess, {"line": [[0, 0.5], [1, 0.5]], "classes": ["car"]}, rid=2)
    both = CameraRules("3", [r, va])
    both.on_boxes(Boxes(cam="3", ts=T0 + 100, w=1920, h=1080, objs=[inside, outside, bike]))
    assert both.crop_only([inside, outside, bike]) == {"car": None, "motorbike": [3], "bus": [], "truck": []}
    # rules that do not read plates: nothing sent
    assert CameraRules("3", [mk(SpeedZone, {"polygon": square, "distance_m": 10})]).crop_only([inside]) is None


def test_crop_only_sync_sends_changes_and_clears():
    from aibox_runner.runner import Runner

    class Eng:
        def __init__(self): self.sent = []
        def _send(self, cmd): self.sent.append(cmd); return True

    class RS:
        def __init__(self, want): self.want = want
        def crop_only(self, objs): return self.want

    fake = type("R", (), {})()
    fake.engine = Eng()
    fake.SKIP_RESEND_S = Runner.SKIP_RESEND_S
    Runner._sync_crop_only(fake, "3", RS({"car": [1], "bus": None}), [])
    Runner._sync_crop_only(fake, "3", RS({"car": [1], "bus": None}), [])     # unchanged and recent: not resent
    assert fake.engine.sent == [{"cmd": "crop_only", "id": "3", "cls": "car", "tracks": [1]}]
    Runner._sync_crop_only(fake, "3", None, [])                               # plate rule removed: list cleared once
    Runner._sync_crop_only(fake, "3", None, [])
    assert fake.engine.sent[1:] == [{"cmd": "crop_only", "id": "3", "cls": "car", "tracks": None}]


def test_liveview_identity_labels_and_colours():
    from aibox_runner.protocol import Boxes
    from aibox_runner.rules import IDENTITY_COLORS, NO_FACE_LABEL, PENDING_LABEL
    ctx = _ctx()
    ctx.employees[0]["category"] = "vip"
    r = mk(FaceRecognition, {"min_stranger_votes": 2, "min_stranger_span_s": 0, "similarity": 0.6, "alert_on": "known", "min_votes": 2}, ctx=ctx)
    cr = CameraRules("3", [r])
    frame = lambda ts: Boxes(cam="3", ts=ts, w=1920, h=1080, objs=[person(1), person(2), person(3), person(4)])
    cr.on_boxes(frame(T0))
    assert cr.display(person(1)) == (PENDING_LABEL, None)          # just appeared, no face yet
    for i in range(2):
        cr.on_attr(_face(1, _unit(1), T0 + i))                         # employee A, tagged VIP
        cr.on_attr(_face(2, _unit(3), T0 + i))                         # employee B (staff)
        cr.on_attr(_face(3, _unit(70 + i), T0 + i))                    # unknown
    assert cr.display(person(1)) == ("VIP · Nguyễn Văn A", IDENTITY_COLORS["vip"])
    assert cr.display(person(2)) == ("Trần Thị B · NV02", IDENTITY_COLORS["staff"])
    assert cr.display(person(3)) == ("Người lạ", IDENTITY_COLORS["stranger"])
    cr.on_boxes(frame(T0 + 11_000))                                    # track 4: no face vote for > 10 s
    assert cr.display(person(4)) == (NO_FACE_LABEL, None)
    # without face rules the plain class label stays
    plain = CameraRules("3", [mk(Intrusion, {})])
    plain.on_boxes(frame(T0))
    assert plain.display(person(1)) == ("person 1", None)


def test_liveview_payload_identity_and_violation_colour():
    from aibox_runner.mqtt import LiveView
    from aibox_runner.protocol import Boxes
    from aibox_runner.rules import ALERT_COLOR, IDENTITY_COLORS
    ctx = _ctx()
    ctx.employees[1]["category"] = "blacklist"
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "known", "min_votes": 2}, ctx=ctx)
    cr = CameraRules("3", [r])
    msg = Boxes(cam="3", ts=T0, w=1920, h=1080, objs=[person(2)])
    cr.on_boxes(msg)
    for i in range(2):
        cr.on_attr(_face(2, _unit(2), T0 + i))
    p = LiveView(min_conf=0.0).build(msg, cr, now=1.0)
    b = p["bounding_boxes"][0]
    assert b["label"] == "DS đen · Trần Thị B"
    assert b["color"] in (IDENTITY_COLORS["blacklist"], ALERT_COLOR)
    assert b["identity"]["category"] == "blacklist" and b["identity"]["employee_id"] == 12


def test_face_fast_known_single_clear_vote_and_votes_survive_low_box_scores():
    r = mk(FaceRecognition, {"similarity": 0.5, "alert_on": "known", "min_votes": 3}, ctx=_ctx())
    run_frames(r, [[person(4)]])
    # one clear frontal face (q 0.9) close to employee A: decided at once (a glance at a ceiling camera)
    ev = r.attr(_face(4, _unit(1) + 0.1 * _unit(98), T0 + 100), T0 + 100)
    assert r.decided[("person", 4)]["employee_id"] == 11 and len(ev) == 1
    # a low-quality vote alone does not decide
    r2 = mk(FaceRecognition, {"similarity": 0.5, "alert_on": "known", "min_votes": 3}, ctx=_ctx())
    run_frames(r2, [[person(5)]])
    r2.attr(Attr(cam="3", track=5, kind="face_emb", vec=list(map(float, _unit(1))), q=0.35, ts=T0), T0)
    assert ("person", 5) not in r2.decided
    # 12 s of frames with a low box score: the vote is kept (refreshed by the face vote), a 2nd vote decides
    run_frames(r2, [[person(5, conf=0.2)]] * 120, start=T0 + 100)
    r2.attr(Attr(cam="3", track=5, kind="face_emb", vec=list(map(float, _unit(1))), q=0.35, ts=T0 + 12_200), T0 + 12_200)
    assert r2.decided[("person", 5)]["employee_id"] == 11


def test_face_low_quality_votes_only_as_strong_known_match():
    r = mk(FaceRecognition, {"similarity": 0.5, "alert_on": "all", "min_votes": 3}, ctx=_ctx())
    run_frames(r, [[person(6), person(7)]])
    low = lambda track, vec, ts: Attr(cam="3", track=track, kind="face_emb", vec=list(map(float, vec)), q=0.0, ts=ts)
    # profile faces (q 0) of employee A, similarity ~1 >= 0.5 + 0.1: they vote, two agreeing votes decide
    r.attr(low(6, _unit(1), T0), T0)
    r.attr(low(6, _unit(1) + 0.05 * _unit(97), T0 + 100), T0 + 100)
    assert r.decided[("person", 6)]["employee_id"] == 11
    # profile faces matching nobody never vote "stranger"
    for i in range(5):
        r.attr(low(7, _unit(60 + i), T0 + i), T0 + i)
    assert ("person", 7) not in r.decided and not r.votes.get(("person", 7))


def test_known_tracks_and_skip_crop_sync():
    from aibox_runner.runner import Runner
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "known", "min_votes": 2}, ctx=_ctx())
    cr = CameraRules("3", [r])
    run_frames(r, [[person(1), person(2)]])
    for i in range(2):
        cr.on_attr(_face(1, _unit(1), T0 + i))        # known
        cr.on_attr(_face(2, _unit(80 + i), T0 + i))   # stranger: keeps being checked
    assert cr.known_tracks() == [1]

    class Eng:
        def __init__(self): self.sent = []
        def _send(self, cmd): self.sent.append(cmd); return True
    fake = type("R", (), {})()
    fake.engine = Eng()
    fake.SKIP_RESEND_S = Runner.SKIP_RESEND_S
    Runner._sync_skip_crop(fake, "3", cr)
    Runner._sync_skip_crop(fake, "3", cr)              # unchanged and recent: not resent
    assert fake.engine.sent == [{"cmd": "skip_crop", "id": "3", "cls": "person", "tracks": [1]},
                                {"cmd": "skip_crop", "id": "3", "cls": "head", "tracks": []}]  # per face class


def test_face_identity_kept_while_box_present_at_low_score():
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "known", "min_votes": 2}, ctx=_ctx())
    cr = CameraRules("3", [r])
    run_frames(r, [[person(1)]])
    cr.on_attr(_face(1, _unit(1), T0))
    assert cr.known_tracks() == [1]
    run_frames(r, [[person(1, conf=0.1)]] * 150, start=T0 + 100)   # 15 s bent down: box score below confidence
    assert cr.known_tracks() == [1] and r.decided[("person", 1)]["employee_id"] == 11
    run_frames(r, [[]] * 120, start=T0 + 20_000)                       # really gone: forgotten after track_gc_s
    assert cr.known_tracks() == []


def test_intrusion_without_zone_is_idle_until_drawn(square):
    r = mk(Intrusion, {"confidence": 0.5, "min_duration_s": 0})    # added in one click, zone not drawn yet
    assert run_frames(r, [[person(1)]] * 20) == [] and not r.violating
    r2 = mk(Intrusion, {"polygon": square, "confidence": 0.5, "min_duration_s": 0})
    assert len(run_frames(r2, [[person(1)]] * 20)) == 1
