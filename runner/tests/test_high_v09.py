"""v0.9.0 high-priority fixes: per-object events not dropped by the rule-wide cooldown, face decisions that change
(stranger -> blacklist, unknown -> decided), vehicle_access per vehicle (class flips, crossing time, lost), illegal
parking across track changes, falls across an id switch."""
from aibox_runner.counters import CounterStore
from aibox_runner.protocol import Attr
from aibox_runner.rules import RuleContext
from aibox_runner.rules.counting import LineCross
from aibox_runner.rules.people import PersonDown
from aibox_runner.rules.recognition import FaceRecognition, UnauthorizedPerson
from aibox_runner.rules.traffic import VehicleAccess
from aibox_runner.rules.zone import IllegalParking, VehicleDetect

from conftest import T0, person, run_frames
from test_rules import _face, _unit

LINE = [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}]


def mk(cls, config, rid=1, ctx=None):
    return cls({"id": rid, "camera_id": 3, "type": cls.type, "config": config}, ctx)


def car(track, x=0.5, y=0.5, w=0.1, h=0.08, **kw):
    return person(track, x=x, y=y, w=w, h=h, cls=kw.pop("cls", "car"), **kw)


def walk(track, y0, y1, n, mk_obj=person, **kw):
    return [[mk_obj(track, y=y0 + (y1 - y0) * i / (n - 1), **kw)] for i in range(n)]


def test_line_cross_every_person_gets_an_event_cooldown_spaces_notifications():
    r = mk(LineCross, {"line": LINE, "cooldown_s": 5, "notify": True})
    frames = [[a[0], b[0]] for a, b in zip(walk(1, 0.3, 0.7, 10), walk(2, 0.3, 0.7, 10, x=0.2))]
    ev = run_frames(r, frames)
    assert sorted(e.track for e in ev) == [1, 2]          # was: the 2nd crossing in 5 s had no event
    assert sorted(e.notify for e in ev) == [False, True]  # one Telegram message per 5 s


def test_vehicle_detect_cars_30s_apart_are_not_dropped(square):
    r = mk(VehicleDetect, {"polygon": square})          # common cooldown 30 s
    ev = run_frames(r, [[car(1)]] * 3)
    ev += run_frames(r, [[car(2, x=0.3)]] * 3, start=T0 + 5000)
    assert [e.track for e in ev] == [1, 2]


def _blacklist_ctx():
    return RuleContext(employees=[{"id": 21, "name": "Đối tượng X", "code": "BL1", "category": "blacklist",
                                   "embeddings": [_unit(5).tolist()]}])


def test_face_stranger_then_blacklist_raises_the_critical_event():
    r = mk(FaceRecognition, {"min_stranger_votes": 3, "min_stranger_span_s": 0, "similarity": 0.6, "alert_on": "stranger", "min_votes": 3, "notify": True},
           ctx=_blacklist_ctx())
    run_frames(r, [[person(4)]])
    ev = []
    for i in range(3):  # far away: votes say stranger
        ev += r.attr(_face(4, _unit(70 + i), T0 + i), T0 + i)
    assert [e.title for e in ev] == ["Phát hiện người lạ"]
    for i in range(15):  # closer: clearly the blacklisted person
        ev += r.attr(_face(4, _unit(5), T0 + 100 + i), T0 + 100 + i)
    assert len(ev) == 2 and ev[1].severity == "critical" and ev[1].notify is True
    assert ev[1].title.startswith("Danh sách đen")


def test_face_cooldown_does_not_block_another_persons_event():
    r = mk(FaceRecognition, {"min_stranger_votes": 3, "min_stranger_span_s": 0, "similarity": 0.6, "alert_on": "stranger", "min_votes": 3}, ctx=_blacklist_ctx())
    run_frames(r, [[person(4), person(5, x=0.2)]])
    ev = []
    for i in range(3):
        ev += r.attr(_face(4, _unit(70 + i), T0 + i), T0 + i)
        ev += r.attr(_face(5, _unit(80 + i), T0 + i), T0 + i)
    assert sorted(e.track for e in ev) == [4, 5]


def test_unauthorized_unknown_then_decided_gets_its_event(square):
    r = mk(UnauthorizedPerson, {"polygon": square, "similarity": 0.6, "unknown_timeout_s": 2},
           ctx=_blacklist_ctx())
    ev = run_frames(r, [[person(7)]] * 25)  # 2.5 s inside, no face yet
    assert [e.extra["reason"] for e in ev] == ["unknown"]
    for i in range(15):
        ev += r.attr(_face(7, _unit(5), T0 + 3000 + i), T0 + 3000 + i)
    assert [e.extra["reason"] for e in ev] == ["unknown", "blacklist"] and ev[1].severity == "critical"


def test_vehicle_access_car_and_truck_tracks_cross_once(tmp_path):
    r = mk(VehicleAccess, {"line": LINE})
    r.counters = CounterStore(tmp_path)
    frames = [[a[0], b[0]] for a, b in zip(walk(1, 0.3, 0.7, 10, mk_obj=car), walk(9, 0.3, 0.7, 10, mk_obj=car,
                                                                                    cls="truck"))]
    run_frames(r, frames)
    assert list(r.passes) == [("car", 1)] and r.shot_wanted == [("car", 1)]   # one pass, snapshot at the crossing
    cross_ts = r.passes[("car", 1)][1]
    ev = r.attr(Attr(cam="3", track=9, kind="plate", text="30A12345", conf=0.9, cls="truck", raw={"area": 2000}),
                T0 + 1500)
    ev += r.attr(Attr(cam="3", track=1, kind="plate", text="30A12345", conf=0.9, cls="car", raw={"area": 2000}),
                 T0 + 1600)
    assert len(ev) == 1 and ev[0].ts == cross_ts and ev[0].extra["event"] == "in"
    assert r.counters.today(r.id, T0)[0] == 1


def test_vehicle_access_lost_after_crossing_logged_in_a_second(tmp_path):
    r = mk(VehicleAccess, {"line": LINE})
    r.counters = CounterStore(tmp_path)
    run_frames(r, walk(2, 0.3, 0.7, 10, mk_obj=car))
    ev = run_frames(r, [[]] * 15, start=T0 + 1000)  # gone, no plate read
    assert len(ev) == 1 and "không đọc được" in ev[0].title and ev[0].ts < T0 + 1000


def test_illegal_parking_keeps_its_timer_across_track_changes(square):
    r = mk(IllegalParking, {"polygon": square, "dwell_s": 20})
    ev = run_frames(r, [[car(1)]] * 100)                              # 10 s parked as car 1
    ev += run_frames(r, [[]] * 150, start=T0 + 10_000)                # occluded 15 s: track 1 GC'd
    ev += run_frames(r, [[car(2, cls="truck")]] * 120, start=T0 + 25_000)  # re-found as truck 2
    assert len(ev) == 1 and ev[0].track == 2 and ev[0].ts < T0 + 26_500  # 20 s after it parked, not 20 s later


def test_person_down_detected_across_an_id_switch():
    r = mk(PersonDown, {"min_down_s": 2})
    standing = [[person(1, w=0.05, h=0.2)]] * 10
    lying = [[person(2, y=0.55, w=0.12, h=0.06)]] * 40               # the fall: a new track id
    ev = run_frames(r, standing) + run_frames(r, lying, start=T0 + 1000)
    assert len(ev) == 1 and ev[0].extra["fall"] is True


def test_plate_event_overview_stored_smaller_plate_crop_from_full_size():
    import io
    from PIL import Image
    from aibox_runner.annotate import annotate, plate_crop
    from aibox_runner.rules.base import Event
    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), (90, 90, 90)).save(buf, "JPEG")
    raw = buf.getvalue()
    ev = Event(rule_id=1, rule_type="plate_recognition", event_type="plate", severity="info", title="Biển số: x",
               camera_id="3", ts=T0, bbox={"x": 0.4, "y": 0.4, "w": 0.2, "h": 0.2}, image_max_w=1280)
    assert Image.open(io.BytesIO(annotate(raw, ev))).size == (1280, 720)
    ev.image_max_w = None
    assert Image.open(io.BytesIO(annotate(raw, ev))).size == (1920, 1080)
    assert Image.open(io.BytesIO(plate_crop(raw, {"x": 0.45, "y": 0.5, "w": 0.05, "h": 0.03}))).width >= 320


def test_person_crop_mode_stores_only_the_person(tmp_path):
    import io, json, threading
    from PIL import Image
    from aibox_runner.events import EventPipeline
    from aibox_runner.protocol import Snap
    from aibox_runner.rules.base import Event

    class Eng:
        def send_snap(self, cam, req): return threading.Event()
        def wait_snap(self, req, timeout):
            Image.new("RGB", (1920, 1080), (90, 90, 90)).save(tmp_path / "s.jpg", "JPEG")
            return Snap(req=req, ok=True, path=str(tmp_path / "s.jpg"), ts=None)

    sent = []
    pipe = EventPipeline(tmp_path / "spool", engine=Eng(), camera_info=lambda c: None, send=sent.append,
                         stop_event=threading.Event())
    pipe.image_mode = "person_crop"
    ev = Event(rule_id=1, rule_type="face_recognition", event_type="face", severity="info", title="Nhân viên: A",
               camera_id="3", ts=T0, cls="person", track=4, bbox={"x": 0.4, "y": 0.2, "w": 0.1, "h": 0.5},
               label="Nguyễn Văn A", crop=True)
    pipe.build(ev, "ev-1")
    pipe.upload_pending()
    import base64
    img = Image.open(io.BytesIO(base64.b64decode(sent[0]["image_base64"])))
    assert max(img.size) <= 480 and img.size[1] > img.size[0]   # the person, portrait, small
    assert "media" not in sent[0]                                  # no separate face crop, no overview


def test_decided_strangers_are_rechecked_every_few_seconds_not_continuously():
    from aibox_runner.protocol import Boxes
    from aibox_runner.rules import CameraRules
    from test_rules import _ctx
    r = mk(FaceRecognition, {"similarity": 0.6, "alert_on": "stranger"}, ctx=_ctx())
    cr = CameraRules("3", [r])
    cr.on_boxes(Boxes(cam="3", ts=T0, w=1920, h=1080, objs=[person(4)]))
    for i in range(8):
        cr.on_attr(_face(4, _unit(60 + i), T0 + 200 * i))
    assert r.decided[("person", 4)]["status"] == "stranger"
    cr.on_boxes(Boxes(cam="3", ts=T0 + 1500, w=1920, h=1080, objs=[person(4)]))
    assert cr.known_tracks() == [4]                       # paused right after its last vote
    cr.on_boxes(Boxes(cam="3", ts=T0 + 1400 + 1100, w=1920, h=1080, objs=[person(4)]))
    assert cr.known_tracks() == []                        # re-check window


def test_face_functions_take_a_head_detector_else_coco6():
    from aibox_runner.capabilities import plan_camera
    face = {"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"], "provides": ["face:detect"]}
    emb = {"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "provides": ["face:embed"]}
    coco = {"id": "coco6_det", "type": "yolo_det", "stage": "frame", "classes": ["person", "car"],
            "provides": ["detect:person", "detect:car"]}
    head = {"id": "head_det", "type": "yolo_det", "stage": "frame", "classes": ["head", "head"],
            "class_quality": ["good", "bad"], "provides": ["detect:head"]}
    rule = {"id": 1, "type": "face_recognition", "config": {}}
    p = plan_camera({"id": 3}, [rule], [coco, head, face, emb])
    assert p.models == ["head_det"] and p.classes["head_det"] == ["head", "head"] and p.missing == []
    p = plan_camera({"id": 3}, [rule], [coco, face, emb])                    # no head model: person boxes
    assert p.models == ["coco6_det"] and p.classes["coco6_det"] == ["person"]
    intr = {"id": 2, "type": "intrusion", "config": {"polygon": [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 1, "y": 1}]}}
    p = plan_camera({"id": 3}, [intr], [head, face, emb])                     # other functions: no model -> idle
    assert p.missing == ["detect:person"] and p.models == []


def test_head_pipeline_one_clear_vote_decides_at_any_quality_stranger_needs_two():
    from test_rules import _ctx
    r = mk(FaceRecognition, {"similarity": 0.5, "alert_on": "all"}, ctx=_ctx())
    run_frames(r, [[person(4, cls="head"), person(5, x=0.2, cls="head")]])
    a = Attr(cam="3", track=4, cls="head", kind="face_emb", vec=list(map(float, _unit(3))), q=0.1, ts=T0)
    ev = r.attr(a, T0)                                      # head crop, low q, sim 1.0: decided on 1 vote
    assert len(ev) == 1 and r.decided[("head", 4)]["status"] == "known"
    s = lambda i: Attr(cam="3", track=5, cls="head", kind="face_emb", vec=list(map(float, _unit(80 + i))), q=0.9, ts=T0 + i)  # noqa: E731
    assert r.attr(s(0), T0) == [] and ("head", 5) not in r.decided
    assert len(r.attr(s(1), T0 + 1000)) == 1 and r.decided[("head", 5)]["status"] == "stranger"
