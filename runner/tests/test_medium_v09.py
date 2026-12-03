"""v0.9.0 medium fixes: timers across ID switches (loitering, queue, parking, speed), crowd without held boxes,
sustain grace, parking car/truck counted once, foot-point zones, stronger evidence for strangers."""
from aibox_runner.rules.counting import CrowdCount
from aibox_runner.rules.people import QueueMonitor
from aibox_runner.rules.recognition import FaceRecognition
from aibox_runner.rules.traffic import ParkingOccupancy, SpeedZone
from aibox_runner.rules.zone import Intrusion, Loitering

from conftest import T0, person, run_frames
from test_rules import _ctx, _face, _unit

FULL = [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 1, "y": 1}, {"x": 0, "y": 1}]


def mk(cls, config, rid=1, ctx=None):
    return cls({"id": rid, "camera_id": 3, "type": cls.type, "config": config}, ctx)


def car(track, x=0.5, y=0.5, w=0.1, h=0.08, **kw):
    return person(track, x=x, y=y, w=w, h=h, cls=kw.pop("cls", "car"), **kw)


def test_loitering_dwell_survives_an_id_switch(square):
    r = mk(Loitering, {"polygon": square, "dwell_s": 6})
    ev = run_frames(r, [[person(1)]] * 40)                                  # 4 s as track 1
    ev += run_frames(r, [[person(2, x=0.51)]] * 30, start=T0 + 4100)        # re-found as track 2
    assert len(ev) == 1 and ev[0].track == 2 and ev[0].extra["dwell_s"] >= 6


def test_queue_wait_is_one_wait_across_an_id_switch(square):
    r = mk(QueueMonitor, {"polygon": square, "max_wait_s": 8, "max_people": 9})
    ev = run_frames(r, [[person(1)]] * 50)
    ev += run_frames(r, [[person(2, x=0.51)]] * 40, start=T0 + 5100)
    assert len(ev) == 1 and ev[0].extra["wait_s"] >= 8


def test_crowd_ignores_held_boxes_and_bridges_a_dip(square):
    r = mk(CrowdCount, {"polygon": FULL, "max_count": 2, "sustain_s": 2})
    three = [person(i, x=0.2 + 0.2 * i) for i in range(3)]
    held = [person(1, x=0.4), person(2, x=0.6), person(7, x=0.2, held=True)]  # an ID switch: old box held
    assert run_frames(r, [held] * 30) == []                                  # 2 real people: no crowd
    ev = run_frames(r, [three] * 15, start=T0 + 3000)
    ev += run_frames(r, [three[:2]] * 2, start=T0 + 4500)                    # one missed frame pair
    ev += run_frames(r, [three] * 10, start=T0 + 4700)
    assert len(ev) == 1


def test_parking_counts_a_car_truck_vehicle_once_and_keeps_its_time():
    r = mk(ParkingOccupancy, {"polygon": FULL, "capacity": 2, "min_stay_s": 2, "sustain_s": 0})
    both = [car(1), car(9, x=0.505, cls="truck"), car(3, x=0.2)]
    run_frames(r, [both] * 30)
    assert r.parked == 2                                                     # not 3
    run_frames(r, [[car(1), car(3, x=0.2)]] * 3, start=T0 + 3000)
    run_frames(r, [[car(4, x=0.5, cls="truck"), car(3, x=0.2)]] * 3, start=T0 + 3400)  # car 1 re-tracked
    assert r.parked == 2


def test_speed_measured_when_lost_inside_and_across_an_id_switch():
    zone = [{"x": 0, "y": 0.2}, {"x": 1, "y": 0.2}, {"x": 1, "y": 0.8}, {"x": 0, "y": 0.8}]
    r = mk(SpeedZone, {"polygon": zone, "distance_m": 20, "speed_limit_kmh": 10})
    seq = [[car(1, y=0.22 + 0.04 * i)] for i in range(8)]                    # half way as track 1
    seq += [[car(2, y=0.22 + 0.04 * i)] for i in range(8, 15)]               # re-found as track 2, then lost
    ev = run_frames(r, seq) + run_frames(r, [[]] * 15, start=T0 + 1500)
    assert len(ev) == 1 and ev[0].ts < T0 + 3000 and ev[0].extra["speed_kmh"] > 10


def test_foot_point_option(square):
    tall = person(1, y=0.15, h=0.2)  # centre 0.15 (outside the 0.2-0.8 square), feet at 0.25 (inside)
    assert run_frames(mk(Intrusion, {"polygon": square, "min_duration_s": 0}), [[tall]] * 5) == []
    assert len(run_frames(mk(Intrusion, {"polygon": square, "min_duration_s": 0, "anchor": "foot"}), [[tall]] * 5)) == 1


def test_stranger_needs_five_votes_over_a_second():
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "stranger"}, ctx=_ctx())
    run_frames(r, [[person(4)]])
    ev = []
    for i in range(4):  # 4 far-away faces in 0.3 s: not enough for a stranger
        ev += r.attr(_face(4, _unit(60 + i)), T0 + 100 * i)
    assert ev == [] and ("person", 4) not in r.decided
    for i in range(4, 12):
        ev += r.attr(_face(4, _unit(60 + i)), T0 + 100 * i)
    assert [e.title for e in ev] == ["Phát hiện người lạ"]
