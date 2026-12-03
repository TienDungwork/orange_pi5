"""v0.8.0 plate reading: decision on zone exit, one vehicle across several tracks, per-plate dedupe, best-shot event
images with the bbox redrawn at the snapped frame, plate crop, per-camera read interval."""
import threading

from PIL import Image

from aibox_runner.events import EventPipeline
from aibox_runner.protocol import Attr, Boxes, Snap, parse_line
from aibox_runner.rules import CameraRules, RuleContext
from aibox_runner.rules.recognition import PlateRecognition
from aibox_runner.rules.traffic import VehicleAccess
from aibox_runner.runner import plate_interval

from conftest import T0, person


def mk(config, rid=1):
    return PlateRecognition({"id": rid, "camera_id": 3, "type": "plate_recognition",
                             "config": {"alert_on": "all", **config}}, RuleContext())


def plate(track, text, ts, cls="car", conf=0.8, area=1500, box=None):
    raw = {"area": area, "box": box or {"x": 0.45, "y": 0.6, "w": 0.05, "h": 0.03}}
    return Attr(cam="3", track=track, kind="plate", text=text, conf=conf, cls=cls, ts=ts, raw=raw)


def frames(cr, seq, start=T0, fps=10):
    """seq: list of obj lists -> (events, last ts)."""
    out, ts = [], start
    for i, objs in enumerate(seq):
        ts = start + int(i * 1000 / fps)
        out += cr.on_boxes(Boxes(cam="3", ts=ts, w=1920, h=1080, objs=objs))
    return out, ts


def test_decided_when_leaving_the_zone_not_when_the_track_ends(square):
    """Two disagreeing reads inside the zone: the plate is decided 2 frames after the vehicle leaves the zone, not
    10 s later when the track disappears."""
    r = mk({"polygon": square})
    cr = CameraRules("3", [r])
    frames(cr, [[person(1, cls="car", y=0.6, w=0.2, h=0.15)]] * 3)
    assert cr.on_attr(plate(1, "30A12345", T0 + 100)) == []
    assert cr.on_attr(plate(1, "30A12845", T0 + 200, conf=0.6)) == []
    ev, _ = frames(cr, [[person(1, cls="car", y=0.6 - 0.05 * i, w=0.2, h=0.15)] for i in range(1, 14)], start=T0 + 300)
    assert len(ev) == 1 and ev[0].extra["plate"] == "30A12345"
    assert ev[0].ts <= T0 + 300 + 1300  # 2 frames after leaving the zone, still on screen


def test_no_rule_wide_cooldown_but_one_event_per_plate():
    r = mk({"cooldown_s": 30})
    cr = CameraRules("3", [r])
    frames(cr, [[person(1, cls="car", x=0.3, w=0.2), person(2, cls="car", x=0.7, w=0.2)]])
    ev = []
    for t in (1, 2):
        ev += cr.on_attr(plate(1, "30A12345", T0 + t))
        ev += cr.on_attr(plate(2, "51G99999", T0 + t))
    assert sorted(e.extra["plate"] for e in ev) == ["30A12345", "51G99999"]  # both vehicles reported
    frames(cr, [[person(5, cls="car", x=0.3, w=0.2)]], start=T0 + 3000)  # same plate again within the window
    assert cr.on_attr(plate(5, "30A12345", T0 + 3001)) + cr.on_attr(plate(5, "30A12345", T0 + 3002)) == []


def test_car_and_truck_tracks_of_one_vehicle_share_votes_and_one_event():
    r = mk({})
    cr = CameraRules("3", [r])
    both = [person(7, cls="car", w=0.2, h=0.15), person(3, cls="truck", x=0.505, w=0.2, h=0.15)]
    frames(cr, [both] * 2)
    ev = cr.on_attr(plate(7, "37A42906", T0 + 50)) + cr.on_attr(plate(3, "37A42906", T0 + 60, cls="truck"))
    assert len(ev) == 1 and r.root(("truck", 3)) == r.root(("car", 7))


def test_motorbike_id_switch_continues_the_vehicle_but_not_a_decided_one():
    r = mk({})
    cr = CameraRules("3", [r])
    frames(cr, [[person(10, cls="motorbike", y=0.6)]] * 3)
    cr.on_attr(plate(10, "14AA64013", T0 + 100, cls="motorbike"))
    # lost for 0.2 s, found again as track 11 a little further
    frames(cr, [[], [], [person(11, cls="motorbike", y=0.58)]], start=T0 + 300)
    assert r.root(("motorbike", 11)) == ("motorbike", 10)
    ev = cr.on_attr(plate(11, "14AA64013", T0 + 700, cls="motorbike"))
    assert len(ev) == 1  # second identical read on the same vehicle
    # a new track where a decided vehicle was lost stays separate (another vehicle following closely)
    frames(cr, [[], [person(12, cls="motorbike", y=0.57)]], start=T0 + 800)
    assert r.root(("motorbike", 12)) == ("motorbike", 12)


def test_crop_only_follows_the_vehicle_root(square):
    r = mk({"polygon": square})
    cr = CameraRules("3", [r])
    frames(cr, [[person(1, cls="car", w=0.2)]])
    for t in (1, 2):
        cr.on_attr(plate(1, "30A12345", T0 + t))
    assert cr.crop_only([person(1, cls="car", w=0.2)])["car"] == []  # decided: no more reads


def test_best_shot_requested_and_attached_to_the_event():
    r = mk({})
    cr = CameraRules("3", [r])
    frames(cr, [[person(4, cls="car", w=0.2)]])
    cr.on_attr(plate(4, "51A80595", T0 + 10, area=900))
    want, drop = cr.take_shots()
    assert [k for _, k in want] == [("car", 4)] and drop == []
    r.set_shot(("car", 4), "shot-a", T0 + 10, {"x": 0.45, "y": 0.6, "w": 0.04, "h": 0.03})
    cr.on_attr(plate(4, "51A80995", T0 + 500, area=2000))  # a clearly better read: new shot, the old one discarded
    want, _ = cr.take_shots()
    assert len(want) == 1
    r.set_shot(("car", 4), "shot-b", T0 + 500, {"x": 0.44, "y": 0.62, "w": 0.06, "h": 0.04})
    _, drop = cr.take_shots()
    assert drop == ["shot-a"] and r.shots[("car", 4)] == "shot-b"
    cr.on_attr(plate(4, "51A80995", T0 + 600, area=900))  # not better: no new shot
    assert cr.take_shots() == ([], [])


def test_event_carries_shot_and_plate_box_and_uncertain_title(square):
    r = mk({})
    cr = CameraRules("3", [r])
    frames(cr, [[person(4, cls="car", w=0.2)]])
    cr.on_attr(plate(4, "51A80595", T0 + 10))
    cr.take_shots()
    r.set_shot(("car", 4), "shot-x", T0 + 10, {"x": 0.45, "y": 0.6, "w": 0.04, "h": 0.03})
    ev = cr.on_attr(plate(4, "51A80595", T0 + 20))
    assert len(ev) == 1 and ev[0].shot == "shot-x" and ev[0].plate_ts == T0 + 10 and ev[0].keys == [("car", 4)]
    assert ev[0].extra["certain"] is True and ev[0].title.startswith("Biển số: ")
    r2 = mk({"min_reads": 9})
    cr2 = CameraRules("3", [r2])
    frames(cr2, [[person(5, cls="car", w=0.2)]])
    cr2.on_attr(plate(5, "5180595", T0 + 10))   # not a VN layout
    ev, _ = frames(cr2, [[]] * 3, start=T0 + 11_000)
    assert ev and "chưa chắc chắn" in ev[0].title and ev[0].extra["certain"] is False


def test_unused_shots_discarded_when_the_vehicle_is_gone():
    r = mk({"alert_on": "blacklist"})  # never alerts -> the shot is never used
    cr = CameraRules("3", [r])
    frames(cr, [[person(4, cls="car", w=0.2)]])
    cr.on_attr(plate(4, "51A80595", T0 + 10))
    cr.take_shots()
    r.set_shot(("car", 4), "shot-z", T0 + 10, None)
    frames(cr, [[]] * 3, start=T0 + 11_000)
    assert cr.take_shots()[1] == ["shot-z"]


def test_vehicle_access_takes_no_shots():
    va = VehicleAccess({"id": 2, "camera_id": 3, "type": "vehicle_access", "config": {"line": [[0, 0.5], [1, 0.5]]}})
    cr = CameraRules("3", [va])
    frames(cr, [[person(4, cls="car", w=0.2)]])
    cr.on_attr(plate(4, "51A80595", T0 + 10))
    assert cr.take_shots() == ([], [])


def test_box_at_interpolates_between_processed_frames():
    cr = CameraRules("3", [])
    cr.on_boxes(Boxes(cam="3", ts=1000, w=1920, h=1080, objs=[person(1, cls="car", x=0.3, w=0.2, h=0.2)]))
    cr.on_boxes(Boxes(cam="3", ts=1100, w=1920, h=1080, objs=[person(1, cls="car", x=0.5, w=0.2, h=0.2)]))
    b = cr.box_at([("car", 1)], 1050)
    assert abs(b["x"] - 0.3) < 1e-3 and abs(b["w"] - 0.2) < 1e-3
    assert cr.box_at([("car", 1)], 1150)["x"] == 0.4      # nearest within 250 ms
    assert cr.box_at([("car", 1)], 2000) is None
    assert cr.box_at([("car", 9), ("car", 1)], 1100)["x"] == 0.4  # any of the vehicle's tracks


def test_snap_ts_parsed():
    s = parse_line('{"t":"snap","req":"a","ok":true,"path":"/x.jpg","ts":1234}')
    assert isinstance(s, Snap) and s.ts == 1234


class ShotEngine:
    def __init__(self, path, ts):
        self.path, self.ts, self.sent = path, ts, []

    def send_snap(self, cam, req):
        self.sent.append(req)
        return threading.Event()

    def wait_snap(self, req, timeout):
        Image.new("RGB", (1920, 1080), (90, 90, 90)).save(self.path, "JPEG")
        return Snap(req=req, ok=True, path=str(self.path), ts=self.ts)


def test_pipeline_uses_the_shot_redraws_bbox_and_adds_plate_crop(tmp_path):
    cr = CameraRules("3", [])
    for i, x in enumerate((0.30, 0.35, 0.40)):
        cr.on_boxes(Boxes(cam="3", ts=1000 + 100 * i, w=1920, h=1080, objs=[person(4, cls="car", x=x, w=0.2, h=0.2)]))
    eng = ShotEngine(tmp_path / "s.jpg", ts=1200)
    sent = []
    pipe = EventPipeline(tmp_path / "spool", engine=eng, camera_info=lambda c: None, send=sent.append,
                         stop_event=threading.Event(), box_at=lambda cam, keys, ts: cr.box_at(keys, ts))
    r = mk({})
    ev = r.make_event(3000, person(4, cls="car", x=0.9, w=0.2, h=0.2), title="Biển số: 51A-805.95")
    ev.shot, ev.keys = "shot-1", [("car", 4)]
    ev.plate_ts, ev.plate_box = 1000, {"x": 0.28, "y": 0.55, "w": 0.04, "h": 0.03}
    pipe.submit(ev)
    assert eng.sent == []  # no new snap: the shot is used
    e, req = pipe._queue.get_nowait()
    path = pipe.build(e, req)
    import json
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert abs(payload["details"]["bbox"]["x"] - 0.3) < 1e-3   # box of the snapped frame (ts 1200), not the event's
    assert abs(e.plate_box["x"] - 0.38) < 1e-3                  # plate moved with the vehicle (+0.10)
    pipe.upload_pending()
    assert sent and sent[0]["media"][0]["label"] == "plate_crop"


def test_pipeline_drops_a_stale_box_when_the_track_is_gone(tmp_path):
    cr = CameraRules("3", [])
    cr.on_boxes(Boxes(cam="3", ts=1000, w=1920, h=1080, objs=[person(4, cls="car", w=0.2)]))
    eng = ShotEngine(tmp_path / "s.jpg", ts=9000)
    pipe = EventPipeline(tmp_path / "spool", engine=eng, camera_info=lambda c: None, send=None,
                         stop_event=threading.Event(), box_at=lambda cam, keys, ts: cr.box_at(keys, ts))
    ev = mk({}).make_event(1000, person(4, cls="car", w=0.2), title="x")
    pipe._box_at = lambda ev, keys, ts, wait_s=0.0: cr.box_at(keys, ts)
    pipe._realign(ev, 9000)
    assert ev.bbox is None


def test_plate_interval_only_when_every_plate_reader_has_a_zone(square):
    zone = {"type": "plate_recognition", "config": {"polygon": square}}
    whole = {"type": "plate_recognition", "config": {}}
    access = {"type": "vehicle_access", "config": {"line": [[0, 0.5], [1, 0.5]]}}
    other = {"type": "intrusion", "config": {"polygon": square}}
    assert plate_interval([zone, other]) == PlateRecognition.zone_read_interval_s
    assert plate_interval([zone, whole]) is None
    assert plate_interval([zone, access]) is None
    assert plate_interval([other]) is None


def test_two_overlapping_motorbikes_stay_two_vehicles():
    """Same class + overlapping boxes = two vehicles one behind the other (the detector's NMS merges real duplicates)."""
    r = mk({})
    cr = CameraRules("3", [r])
    frames(cr, [[person(34, cls="motorbike", y=0.6), person(35, cls="motorbike", y=0.61)]] * 3)
    assert r.root(("motorbike", 35)) != r.root(("motorbike", 34))


def test_sweep_shots_removes_only_old_shot_files(tmp_path):
    import os, time
    from aibox_runner.runner import sweep_shots
    old, new, other = tmp_path / "shot-1-a.jpg", tmp_path / "shot-1-b.jpg", tmp_path / "ev-1.jpg"
    for p in (old, new, other):
        p.write_bytes(b"x")
    t = time.time() - 500
    os.utime(old, (t, t)); os.utime(other, (t, t))
    assert sweep_shots(str(tmp_path)) == 1 and not old.exists() and new.exists() and other.exists()


def test_vehicle_lost_inside_the_zone_is_decided_after_a_second_not_ten(square):
    r = mk({"polygon": square, "min_reads": 9})
    cr = CameraRules("3", [r])
    frames(cr, [[person(1, cls="motorbike", y=0.6)]] * 3)
    cr.on_attr(plate(1, "14AA42770", T0 + 100, cls="motorbike"))
    ev, _ = frames(cr, [[]] * 8, start=T0 + 300)      # gone (0.8 s): not yet
    assert ev == []
    ev, _ = frames(cr, [[]] * 6, start=T0 + 1100)     # 1 s after the last box
    assert len(ev) == 1 and ev[0].extra["plate"] == "14AA42770" and ev[0].ts <= T0 + 1700


def test_history_keeps_boxes_long_enough_for_a_late_event():
    cr = CameraRules("3", [])
    for i in range(100):  # 10 s at 10 fps
        cr.on_boxes(Boxes(cam="3", ts=1000 + 100 * i, w=1920, h=1080, objs=[person(4, cls="car", x=0.1 + 0.005 * i)]))
    assert cr.box_at([("car", 4)], 1500) is not None


def test_box_at_uses_the_frames_detection_box_not_the_smoothed_one():
    from aibox_runner.protocol import parse_line
    line = ('{"t":"boxes","cam":"3","ts":1000,"w":1920,"h":1080,"objs":[{"x":0.30,"y":0.4,"w":0.2,"h":0.2,"cx":0.45,'
            '"cy":0.5,"rx":0.35,"ry":0.4,"rw":0.2,"rh":0.2,"cls":"car","conf":0.9,"track":4,"held":false}]}')
    msg = parse_line(line)
    cr = CameraRules("3", [])
    cr.on_boxes(msg)
    assert cr.box_at([("car", 4)], 1000)["x"] == 0.35   # detection box of that very frame
    assert msg.objs[0].bbox()["x"] == 0.30               # LiveView keeps the smoothed one
