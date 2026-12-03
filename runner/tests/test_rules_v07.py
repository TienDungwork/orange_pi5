"""v0.7 functions: vehicle_access, speed, parking_occupancy, queue, person_down, tailgating."""
import numpy as np

from aibox_runner.counters import CounterStore
from aibox_runner.protocol import Attr, Boxes
from aibox_runner.rules import CameraRules, RuleContext, rule_requires
from aibox_runner.rules.people import PersonDown, QueueMonitor, Tailgating
from aibox_runner.rules.traffic import ParkingOccupancy, SpeedZone, VehicleAccess

from conftest import T0, person, run_frames

LINE = [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}]  # drawn left -> right: a_to_b = top -> bottom


def mk(cls, config, rid=1, ctx=None):
    return cls({"id": rid, "camera_id": 3, "type": cls.type, "config": config}, ctx)


def car(track, x=0.5, y=0.5, w=0.1, h=0.08, **kw):
    return person(track, x=x, y=y, w=w, h=h, cls=kw.pop("cls", "car"), **kw)


def plate(track, text, conf=0.9, cls="car", ts=None):
    return Attr(cam="3", track=track, kind="plate", text=text, conf=conf, cls=cls, ts=ts,
                raw={"area": 2000, "good": True})


def walk(track, y0, y1, n, mk_obj=car, **kw):
    """n frames moving the centre from y0 to y1."""
    return [[mk_obj(track, y=y0 + (y1 - y0) * i / (n - 1), **kw)] for i in range(n)]


# ------------------------------------------------------------------ vehicle_access
def test_vehicle_access_logs_in_and_out_with_plate_and_stay(tmp_path):
    ctx = RuleContext(plates=[{"plate": "30A12345", "list": "white", "owner": "Anh A"}])
    r = mk(VehicleAccess, {"line": LINE}, ctx=ctx)
    r.counters = CounterStore(tmp_path)
    ev = run_frames(r, walk(1, 0.3, 0.7, 10))  # crosses top -> bottom = in, plate not read yet
    assert ev == [] and ("car", 1) in r.passes
    ev = r.attr(plate(1, "30A-123.45"), T0 + 1000) + r.attr(plate(1, "30A12345"), T0 + 1100)
    assert len(ev) == 1
    e = ev[0]
    assert e.extra["event"] == "in" and e.extra["plate"] == "30A12345" and e.extra["list"] == "white"
    assert e.extra["owner"] == "Anh A" and e.extra["inside"] == 1 and e.title == "Xe vào: 30A-123.45"
    # an hour later the same car leaves (new track): the event carries the stay
    later = T0 + 3_600_000
    r.attr(plate(7, "30A12345", ts=later), later)
    r.attr(plate(7, "30A12345", ts=later), later)  # decided before it crosses
    ev = run_frames(r, walk(7, 0.7, 0.3, 10), start=later)
    assert len(ev) == 1 and ev[0].extra["event"] == "out" and ev[0].extra["stay_s"] >= 3599
    assert ev[0].extra["inside"] == 0 and "(đỗ 1:00:" in ev[0].title
    # the vehicles-inside registry is persisted next to the counters spool
    assert (tmp_path / "vehicle_access_1.json").exists()


def test_vehicle_access_unread_plate_logged_at_track_end_and_filters():
    r = mk(VehicleAccess, {"line": LINE})
    ev = run_frames(r, walk(2, 0.3, 0.7, 10))
    ev += run_frames(r, [[]] * 120, start=T0 + 1000)  # track gone (gc after 10 s)
    assert len(ev) == 1 and ev[0].extra["plate"] is None and "không đọc được" in ev[0].title
    # alert_on=blacklist: a white car is logged (registry) but raises nothing; a black one always does
    ctx = RuleContext(plates=[{"plate": "51G99999", "list": "black"}])
    rb = mk(VehicleAccess, {"line": LINE, "alert_on": "blacklist"}, ctx=ctx)
    run_frames(rb, walk(3, 0.3, 0.7, 10))
    assert rb.attr(plate(3, "30A12345"), T0 + 1000) + rb.attr(plate(3, "30A12345"), T0 + 1100) == []
    run_frames(rb, walk(4, 0.3, 0.7, 10), start=T0 + 2000)
    ev = rb.attr(plate(4, "51G99999"), T0 + 3000) + rb.attr(plate(4, "51G99999"), T0 + 3100)
    assert len(ev) == 1 and ev[0].severity == "critical" and ev[0].extra["list"] == "black"


def test_vehicle_access_overstay_once_and_requires_plate_models():
    r = mk(VehicleAccess, {"line": LINE, "max_stay_h": 1})
    run_frames(r, walk(1, 0.3, 0.7, 10))
    r.attr(plate(1, "30A12345"), T0 + 1000)
    r.attr(plate(1, "30A12345"), T0 + 1100)
    ev = run_frames(r, [[]] * 3, start=T0 + 3_700_000) + run_frames(r, [[]] * 3, start=T0 + 3_800_000)
    assert [e.extra["event"] for e in ev] == ["overstay"] and "30A-123.45" in ev[0].title
    req = rule_requires({"type": "vehicle_access", "config": {"classes": ["car"]}})
    assert "plate:detect" in req and "plate:read" in req and "detect:car" in req
    assert mk(VehicleAccess, {}).active(T0) is False  # no line drawn: idle


# ------------------------------------------------------------------ speed
ROAD = [{"x": 0.3, "y": 0.2}, {"x": 0.7, "y": 0.2}, {"x": 0.7, "y": 0.8}, {"x": 0.3, "y": 0.8}]  # 60 % of the height


def test_speed_measured_across_the_zone_and_alerts_over_the_limit():
    r = mk(SpeedZone, {"polygon": ROAD, "distance_m": 20, "speed_limit_kmh": 30})
    # 0.1 -> 0.9 in 2 s at 10 fps: inside 0.2..0.8 for ~1.5 s over the full zone -> 20 m / 1.5 s = 48 km/h
    ev = run_frames(r, walk(1, 0.1, 0.9, 21))
    ev += run_frames(r, [[car(1, y=0.95)]] * 10, start=T0 + 2100)
    assert len(ev) == 1
    v = ev[0].extra["speed_kmh"]
    assert 42 < v < 54 and ev[0].extra["limit_kmh"] == 30 and ev[0].title.startswith("Vượt tốc độ")
    # slow car: measured (label + counter) but no event
    r2 = mk(SpeedZone, {"polygon": ROAD, "distance_m": 20, "speed_limit_kmh": 30})
    ev = run_frames(r2, walk(2, 0.1, 0.9, 81)) + run_frames(r2, [[car(2, y=0.95)]] * 10, start=T0 + 8100)
    assert ev == [] and r2.count == 1 and r2.labels[("car", 2)].endswith("km/h")


def test_speed_skips_partial_traversal_and_reads_plate_when_asked():
    r = mk(SpeedZone, {"polygon": ROAD, "distance_m": 20, "speed_limit_kmh": 10})
    # appears in the middle of the zone: covers < 60 % of it -> not measured
    ev = run_frames(r, walk(1, 0.55, 0.9, 8)) + run_frames(r, [[car(1, y=0.95)]] * 10, start=T0 + 800)
    assert ev == [] and r.count == 0
    rp = mk(SpeedZone, {"polygon": ROAD, "distance_m": 20, "speed_limit_kmh": 10, "read_plate": True,
                        "classes": ["car"]})
    assert "plate:read" in rule_requires({"type": "speed", "config": rp.cfg})
    run_frames(rp, walk(1, 0.1, 0.5, 6))
    rp.attr(plate(1, "30A12345"), T0 + 600)
    ev = run_frames(rp, walk(1, 0.5, 0.95, 10), start=T0 + 600) + run_frames(rp, [[car(1, y=0.95)]] * 10, start=T0 + 1600)
    assert len(ev) == 1 and ev[0].extra["plate"] == "30A12345"


# ------------------------------------------------------------------ parking_occupancy
def test_parking_full_and_free_with_stay_and_sustain(square):
    r = mk(ParkingOccupancy, {"polygon": square, "capacity": 2, "min_stay_s": 2, "sustain_s": 1})
    parked = [car(1, x=0.3), car(2, x=0.6)]
    ev = run_frames(r, [parked] * 50)
    assert len(ev) == 1 and ev[0].extra["status"] == "full" and ev[0].extra["free"] == 0
    assert "Còn trống 0" in r.texts[0]
    ev = run_frames(r, [[car(1, x=0.3)]] * 30, start=T0 + 5000)
    assert len(ev) == 1 and ev[0].extra["status"] == "free" and ev[0].extra["free"] == 1
    # a car just driving through never counts as parked
    r2 = mk(ParkingOccupancy, {"polygon": square, "capacity": 1, "min_stay_s": 5, "sustain_s": 0})
    assert run_frames(r2, walk(5, 0.1, 0.9, 30)) == []


# ------------------------------------------------------------------ queue
def test_queue_length_and_long_wait(square):
    r = mk(QueueMonitor, {"polygon": square, "max_people": 2, "sustain_s": 2, "max_wait_s": 5})
    people = [person(i, x=0.3 + 0.1 * i) for i in range(1, 4)]
    ev = run_frames(r, [people] * 70)  # 7 s
    kinds = sorted(e.title.split(" (")[0] for e in ev)
    assert kinds.count("Hàng chờ quá dài") == 1 and kinds.count("Khách chờ quá lâu") == 3
    assert "3 người" in r.texts[0]
    # people leave: their waits are averaged
    run_frames(r, [[]] * 120, start=T0 + 7000)  # tracks end (gc after 10 s)
    assert r.avg_wait() is not None and r.avg_wait() > 6


# ------------------------------------------------------------------ person_down
def lying(track, x=0.5, y=0.7):
    return person(track, x=x, y=y, w=0.2, h=0.15)  # 16:9 frame: pixel ratio (0.2*16/9)/0.15 = 2.4


def test_person_down_after_standing_and_not_for_people_lying_from_the_start():
    r = mk(PersonDown, {"min_down_s": 3})
    stand = [[person(1, y=0.6, w=0.05, h=0.3)]] * 10
    ev = run_frames(r, stand + [[lying(1)]] * 50)
    assert len(ev) == 1 and ev[0].title == "Phát hiện người ngã" and ev[0].extra["fall"] is True
    assert ev[0].severity == "critical"
    r2 = mk(PersonDown, {"min_down_s": 3})
    assert run_frames(r2, [[lying(2)]] * 60) == []          # never seen standing
    r3 = mk(PersonDown, {"min_down_s": 3, "require_fall": False})
    ev = run_frames(r3, [[lying(3)]] * 60)
    assert len(ev) == 1 and ev[0].title == "Người nằm bất động"


def test_person_down_frame_aspect_from_boxes():
    r = mk(PersonDown, {"min_down_s": 1, "require_fall": False})
    cr = CameraRules("3", [r])
    o = person(1, w=0.15, h=0.2)  # square-ish: lying in 16:9 (ratio 1.33), not in a 9:16 portrait frame (0.42)
    cr.on_boxes(Boxes(cam="3", ts=T0, w=720, h=1280, objs=[o]))
    assert r.frame_aspect < 1 and r.ratio(o) < 1.1


# ------------------------------------------------------------------ tailgating
def _unit(seed, dim=8):
    v = np.random.default_rng(seed).normal(size=dim)
    return v / np.linalg.norm(v)


def _face(track, vec, ts):
    return Attr(cam="3", track=track, kind="face_emb", vec=list(map(float, vec)), q=0.9, ts=ts)


def test_tailgating_stranger_follows_employee():
    ctx = RuleContext(employees=[{"id": 11, "name": "Nguyễn Văn A", "code": "NV01", "embeddings": [_unit(1).tolist()]}])
    r = mk(Tailgating, {"line": LINE, "window_s": 3, "decide_wait_s": 2}, ctx=ctx)
    r.attr(_face(1, _unit(1), T0), T0)                       # employee A recognised
    frames = [[person(1, y=0.3 + 0.04 * i), person(2, x=0.6, y=0.25 + 0.04 * i)] for i in range(12)]
    ev = run_frames(r, frames + [[]] * 60)
    assert len(ev) == 1
    e = ev[0]
    assert e.extra["known_names"] == ["Nguyễn Văn A"] and e.extra["unrecognised_count"] == 1
    assert e.track == 2 and e.title.startswith("Đi theo đuôi")


def test_tailgating_alone_or_all_known_is_fine():
    ctx = RuleContext(employees=[{"id": 11, "name": "A", "embeddings": [_unit(1).tolist()]},
                                 {"id": 12, "name": "B", "embeddings": [_unit(2).tolist()]}])
    r = mk(Tailgating, {"line": LINE, "window_s": 3, "decide_wait_s": 2}, ctx=ctx)
    r.attr(_face(1, _unit(1), T0), T0)
    r.attr(_face(2, _unit(2), T0), T0)
    frames = [[person(1, y=0.3 + 0.04 * i), person(2, x=0.6, y=0.3 + 0.04 * i)] for i in range(12)]
    assert run_frames(r, frames + [[]] * 60) == []
    r2 = mk(Tailgating, {"line": LINE}, ctx=ctx)
    assert run_frames(r2, walk(5, 0.3, 0.7, 12, mk_obj=person) + [[]] * 100) == []  # one stranger alone


# ------------------------------------------------------------------ heatmap
def test_heatmap_accumulates_presence_seconds_at_the_ground_point():
    from aibox_runner.rules.analytics import Heatmap
    store = CounterStore()
    r = mk(Heatmap, {"classes": ["person", "car"]})
    r.counters = store
    # a person standing at x 0.5, feet at y 0.6 for 3 s at 10 fps, a car moving along the bottom
    frames = [[person(1, x=0.5, y=0.5, h=0.2), car(2, x=0.1 + 0.02 * i, y=0.9, h=0.08), person(3, held=True)]
              for i in range(31)]
    run_frames(r, frames)
    items = store.take(include_partial=True)
    cells = {}
    for it in items:
        assert it["heat"]["grid"] == [48, 27]
        for cls, c in it["heat"]["cells"].items():
            for idx, v in c.items():
                cells.setdefault(cls, {}).setdefault(int(idx), 0.0)
                cells[cls][int(idx)] += v
    feet = int(0.6 * 27) * 48 + int(0.5 * 48)
    assert abs(cells["person"][feet] - 3.0) < 0.05 and len(cells["person"]) == 1  # the held box adds nothing
    assert abs(sum(cells["car"].values()) - 3.0) < 0.05 and len(cells["car"]) > 5   # spread along its path
    assert all(it["in_count"] == 0 and it["samples"] == 0 for it in items)


def test_heatmap_survives_the_spool(tmp_path):
    from aibox_runner.rules.analytics import Heatmap
    sent = []
    store = CounterStore(tmp_path, send=sent.extend)
    r = mk(Heatmap, {})
    r.counters = store
    run_frames(r, [[person(1)]] * 11)
    assert store.flush(include_partial=True) and sent and "heat" in sent[0]
    # a failed spool write is restored into memory with its cells
    items = [{**sent[0]}]
    store._restore(items)
    again = store.take(include_partial=True)
    assert again[0]["heat"]["cells"] == sent[0]["heat"]["cells"]
