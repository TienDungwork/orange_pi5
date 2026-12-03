import base64
import io
import json
import threading

from PIL import Image

from aibox_runner.api import ApiError
from aibox_runner.events import EventPipeline, build_payload, source_event_id
from aibox_runner.mqtt import LiveView
from aibox_runner.protocol import Boxes, Snap
from aibox_runner.rules import CameraRules
from aibox_runner.rules.zone import Intrusion

from conftest import T0, person, run_frames


def _event(square):
    r = Intrusion({"id": 12, "camera_id": 3, "type": "intrusion", "config": {"polygon": square, "min_duration_s": 0}})
    return run_frames(r, [[person(17, conf=0.82)]])[0]


def test_payload_shape(square):
    ev = _event(square)
    p = build_payload(ev, {"id": 3, "code": "c3"}, "QUJD")
    assert set(p) == {"source_event_id", "camera_code", "ai_rule_id", "event_type", "severity", "occurred_at",
                      "image_base64", "details"}
    assert p["source_event_id"] == f"r12-cam3-t17-{T0}" == source_event_id(ev)
    assert p["camera_code"] == "c3" and p["ai_rule_id"] == 12 and p["event_type"] == "intrusion"
    assert p["severity"] == "warning" and p["occurred_at"].endswith("Z") and "T" in p["occurred_at"]
    d = p["details"]
    assert d["title"] == "Xâm nhập vùng cấm" and d["track_id"] == 17 and d["class"] == "person"
    assert d["confidence"] == 0.82 and set(d["bbox"]) == {"x", "y", "w", "h"} and d["extra"] == {}
    json.dumps(p)  # serializable
    assert "image_base64" not in build_payload(ev, None)
    assert build_payload(ev, None)["camera_code"] == "3"


class FakeEngine:
    def __init__(self, path):
        self.path = path
        self.snaps = []

    def send_snap(self, cam, req):
        self.snaps.append((cam, req))
        return threading.Event()

    def wait_snap(self, req, timeout):
        if self.path is None:
            return None
        Image.new("RGB", (1280, 720), (10, 20, 30)).save(self.path, "JPEG")
        return Snap(req=req, ok=True, path=str(self.path))


def test_pipeline_snap_annotate_spool_upload(tmp_path, square):
    sent = []
    snap = tmp_path / "snap.jpg"
    eng = FakeEngine(snap)
    pipe = EventPipeline(tmp_path / "spool", engine=eng, camera_info=lambda c: {"code": "c3"}, send=sent.append,
                         stop_event=threading.Event())
    ev = _event(square)
    pipe.submit(ev)
    assert eng.snaps and eng.snaps[0][0] == "3"
    item = pipe._queue.get_nowait()
    path = pipe.build(*item)
    assert path.exists() and path.with_suffix(".jpg").exists() and not snap.exists()  # snap file consumed
    assert pipe.upload_pending()
    assert len(sent) == 1 and sent[0]["image_base64"]
    img = Image.open(io.BytesIO(base64.b64decode(sent[0]["image_base64"])))
    assert img.size == (1280, 720)
    px = img.convert("RGB").getpixel((int(0.5 * 1280), int(0.5 * 720)))
    assert px[0] > px[2]  # red-tinted zone fill
    assert list((tmp_path / "spool" / "sent").glob("*.json")) and not list(pipe.pending.glob("*.json"))


def test_pipeline_no_image_and_rejected(tmp_path, square):
    def reject(payload):
        raise ApiError("bad", 422, "validation")
    pipe = EventPipeline(tmp_path, engine=FakeEngine(None), camera_info=lambda c: None, send=reject,
                         stop_event=threading.Event())
    ev = _event(square)
    pipe.build(ev, "ev-1")
    assert pipe.no_image == 1
    pipe.upload_pending()
    assert list((tmp_path / "rejected").glob("*.json")) and list((tmp_path / "rejected").glob("*.error.txt"))
    assert pipe.metrics()["rejected"] == 1 and pipe.metrics()["pending"] == 0


def test_pipeline_retry_keeps_pending(tmp_path, square):
    stop = threading.Event()
    calls = []

    def down(payload):
        calls.append(1)
        stop.set()  # make the retry wait return immediately
        raise ApiError("down", 503)
    pipe = EventPipeline(tmp_path, engine=None, camera_info=lambda c: None, send=down, stop_event=stop)
    pipe.build(_event(square), "ev-2")
    assert pipe.upload_pending() is False
    assert pipe.metrics()["pending"] == 1 and calls


def test_duplicate_409_counts_as_sent(tmp_path, square):
    def dup(payload):
        raise ApiError("dup", 409)
    pipe = EventPipeline(tmp_path, engine=None, camera_info=lambda c: None, send=dup, stop_event=threading.Event())
    pipe.build(_event(square), "ev-3")
    pipe.upload_pending()
    assert pipe.metrics()["pending"] == 0 and pipe.uploaded == 1


def test_liveview_payload(square):
    r = Intrusion({"id": 12, "camera_id": 3, "type": "intrusion", "config": {"polygon": square, "min_duration_s": 0}})
    rs = CameraRules("3", [r])
    lv = LiveView(min_conf=0.3)
    inside, outside, weak = person(1), person(2, x=0.05), person(3, x=0.9, conf=0.2)
    msg = Boxes(cam="3", ts=T0, w=1920, h=1080, objs=[inside, outside, weak])
    rs.on_boxes(msg)
    p = lv.build(msg, rs, now=0.0)
    assert p["camera_id"] == 3 and p["timestamp"] == T0 / 1000 and p["alert"] is True
    assert [b["label"] for b in p["bounding_boxes"]] == ["person 1", "person 2"]  # weak track hidden
    colors = {b["label"]: b["color"] for b in p["bounding_boxes"]}
    assert colors["person 1"] == "#ef4444" and colors["person 2"] != "#ef4444"
    assert p["polygons"][0]["points"][0] == {"x": 0.2, "y": 0.2} and p["polygons"][0]["label"]
    assert p["labels"] == ["person"]
    # hysteresis: track 1 drops below min_conf but stays visible
    msg2 = Boxes(cam="3", ts=T0 + 100, w=1920, h=1080, objs=[person(1, conf=0.1)])
    p2 = lv.build(msg2, rs, now=0.1)
    assert [b["track_id"] for b in p2["bounding_boxes"]] == [1]
    # empty frame passes through once so the overlay clears
    lv2 = LiveView(min_conf=0.3, interval_s=10)
    assert lv2.build(Boxes("4", T0, 1, 1, [person(1)]), None, now=0.0) is not None
    assert lv2.build(Boxes("4", T0, 1, 1, [person(1)]), None, now=1.0) is None
    e = lv2.build(Boxes("4", T0, 1, 1, []), None, now=2.0)
    assert e is not None and e["bounding_boxes"] == [] and e["camera_id"] == 4


def test_mqtt_bus_callbacks_without_broker():
    from types import SimpleNamespace

    from aibox_runner.mqtt import MqttBus
    fired = []
    bus = MqttBus("127.0.0.1", 1883, username="aibox", password="x", prefix="aibox",
                  on_config_changed=lambda: fired.append(1))
    subs = []
    client = SimpleNamespace(subscribe=lambda topic, qos=0: subs.append(topic))
    bus._on_connect(client, None, None, SimpleNamespace(is_failure=False))
    assert bus.connected and subs == ["aibox/config/changed"]
    bus._on_message(client, None, SimpleNamespace(topic="aibox/config/changed", payload=b"{}"))
    assert fired == [1]
    assert bus.metadata_topic(3) == "aibox/camera/3/metadata"
    published = []
    bus.client = SimpleNamespace(publish=lambda t, p, qos=0: published.append((t, p)) or SimpleNamespace(rc=0))
    bus.publish_json("aibox/camera/3/metadata", {"label": "Nguyễn Văn A"})
    assert bus.published == 1 and "Nguyễn" in published[0][1]
