"""Runner orchestration with stubs + a real EngineManager driving tools/fake_engine.py."""
import sys
import threading
import time
from pathlib import Path

from aibox_runner.config import Settings
from aibox_runner.engine import EngineManager, engine_env
from aibox_runner.protocol import Attr, Boxes, CamState, Snap, Stat
from aibox_runner.runner import Runner

from conftest import T0, person
from test_capabilities import COCO, FACE_DET, FACE_EMB, FIRE, PERSON

FAKE_ENGINE = Path(__file__).resolve().parents[1] / "tools" / "fake_engine.py"

CONFIG = {
    "version": 3,
    "cameras": [
        {"id": 3, "code": "c3", "name": "Cổng", "rtsp_url": "rtsp://127.0.0.1:8554/restream/c3",
         "source_url": "rtsp://cam/3", "is_active": True, "fps": 10, "codec": "h264", "width": 1920, "height": 1080},
        {"id": 4, "code": "c4", "name": "Kho", "rtsp_url": "rtsp://127.0.0.1:8554/restream/c4", "is_active": True},
        {"id": 5, "code": "c5", "name": "Off", "rtsp_url": "rtsp://127.0.0.1:8554/restream/c5", "is_active": False},
    ],
    "rules": [
        {"id": 12, "camera_id": 3, "type": "intrusion", "is_enabled": True,
         "config": {"polygon": [{"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.2}, {"x": 0.8, "y": 0.8}, {"x": 0.2, "y": 0.8}],
                    "confidence": 0.6, "min_duration_s": 0}, "event_type": "intrusion",
         "requires": ["detect:person"]},
        {"id": 13, "camera_id": 3, "type": "fire_smoke", "is_enabled": True, "config": {"confidence": 0.4}},
        {"id": 14, "camera_id": 4, "type": "intrusion", "is_enabled": False, "config": {}},
        {"id": 15, "camera_id": 5, "type": "intrusion", "is_enabled": True, "config": {}},
    ],
    "models": [PERSON, COCO, FIRE, FACE_DET, FACE_EMB],
    "employees": [{"id": 1, "name": "A", "code": "NV1", "embeddings": [[1.0, 0.0]]}],
    "plates": [],
    "settings": {},
}


class StubApi:
    def __init__(self, cfg):
        self.cfg = cfg
        self.events, self.statuses = [], []

    def get_config(self):
        return self.cfg

    def post_event(self, p):
        self.events.append(p)

    def post_status(self, s):
        self.statuses.append(s)

    def close(self):
        pass


class StubEngine:
    def __init__(self):
        self.models, self.cams = {}, {}
        self.failed, self.loaded = {}, []
        self.running, self.restarts = True, 0
        self.snaps = []

    def apply(self, models, cams):
        self.models, self.cams = models, cams

    def camera_ids(self):
        return set(self.cams)

    def send_snap(self, cam, req):
        self.snaps.append(req)

    def wait_snap(self, req, timeout):
        return None


class StubMqtt:
    connected, published, dropped = True, 0, 0

    def __init__(self):
        self.out = []

    def metadata_topic(self, cid):
        return f"aibox/camera/{cid}/metadata"

    def publish_json(self, topic, payload, qos=0):
        self.out.append((topic, payload))


def make_runner(tmp_path):
    s = Settings()
    s.spool_dir = str(tmp_path / "spool")
    s.models_dir = "/var/lib/aibox/models"
    api, eng, mq = StubApi(CONFIG), StubEngine(), StubMqtt()
    return Runner(s, api=api, engine=eng, mqtt=mq, probe=False), api, eng, mq


def test_apply_config_builds_engine_state(tmp_path):
    r, api, eng, mq = make_runner(tmp_path)
    assert r.refresh_config()
    assert set(eng.cams) == {"3"}  # cam 4: no enabled rule, cam 5: inactive
    cmd = eng.cams["3"]
    assert cmd == {"cmd": "camera", "id": "3", "url": "rtsp://127.0.0.1:8554/restream/c3", "codec": "h264",
                   "width": 1920, "height": 1080, "fps": 10.0, "models": ["person_det"], "crop_models": [],
                   "lowfps_models": ["fire_smoke"], "classes": {"person_det": ["person"], "fire_smoke": ["fire", "smoke"]},
                   "conf": 0.4}
    # every model of the config is loaded (the API marks it available only once reported loaded)
    assert set(eng.models) == {"person_det", "coco_det", "fire_smoke", "face_det", "face_emb"}
    assert eng.models["person_det"]["files"]["8"] == "/var/lib/aibox/models/p_b8.cix"
    assert (tmp_path / "spool" / "config.json").exists()
    # rule objects survive an identical refresh (dwell timers are not reset)
    obj = r.rule_sets["3"].rules[0]
    r.refresh_config()
    assert r.rule_sets["3"].rules[0] is obj


def test_messages_flow_to_events_mqtt_status(tmp_path):
    r, api, eng, mq = make_runner(tmp_path)
    r.refresh_config()
    r.on_message(CamState(cam="3", up=True))
    r.on_message(Boxes(cam="3", ts=T0, w=1920, h=1080, objs=[person(1), person(2, x=0.05)]))
    assert len(eng.snaps) == 1 and eng.snaps[0].startswith("ev-r12-cam3-t1-")
    topic, payload = mq.out[-1]
    assert topic == "aibox/camera/3/metadata" and payload["alert"] and len(payload["polygons"]) == 1
    r.on_message(Attr(cam="3", track=1, kind="face_emb", vec=[1.0, 0.0]))  # no face rule: ignored
    r.on_message(Stat({"decoded_fps": 10, "per_cam": {"3": {"proc": 9.5, "dec": 10}}}))
    st = r.status()
    assert st["cameras"]["3"]["up"] and st["cameras"]["3"]["fps"] == 9.5 and st["engine"]["decoded_fps"] == 10
    assert st["config_version"] == 3 and st["rules"]["12"]["type"] == "intrusion" and "models_loaded" in st
    item = r.events._queue.get_nowait()
    r.events.build(*item)
    r.events.upload_pending()
    assert api.events and api.events[0]["camera_code"] == "c3" and api.events[0]["ai_rule_id"] == 12


def test_engine_env():
    env = engine_env({"LD_LIBRARY_PATH": "/x"})
    assert env["LD_LIBRARY_PATH"] == "/usr/share/cix/lib/onnxruntime:/usr/share/cix/lib:/x"
    assert env["MALLOC_MMAP_THRESHOLD_"] == "131072" and env["MALLOC_ARENA_MAX"] == "2"


def test_engine_manager_with_fake_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("AIBOX_SNAP_DIR", str(tmp_path))
    stop = threading.Event()
    got = []
    eng = EngineManager([sys.executable, str(FAKE_ENGINE)], on_message=got.append, stop_event=stop)
    eng.apply({"person_det": {"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame", "files": {}}},
              {"3": {"cmd": "camera", "id": "3", "url": "rtsp://x", "fps": 20, "models": ["person_det"],
                     "crop_models": [], "lowfps_models": [], "classes": {"person_det": ["person"]}, "conf": 0.5}})
    eng.start()
    try:
        deadline = time.time() + 20
        while time.time() < deadline and not any(isinstance(m, Boxes) for m in got):
            time.sleep(0.05)
        boxes = [m for m in got if isinstance(m, Boxes)]
        assert boxes and boxes[0].cam == "3"
        assert eng.loaded == ["person_det"]
        snap = eng.snap("3", "ev-test", timeout=5)
        assert isinstance(snap, Snap) and snap.ok and Path(snap.path).read_bytes()[:2] == b"\xff\xd8"
        # diff: removing the camera sends del, the fake engine stops emitting it
        eng.apply({}, {})
        time.sleep(0.3)
        n = len([m for m in got if isinstance(m, Boxes)])
        time.sleep(0.5)
        assert len([m for m in got if isinstance(m, Boxes)]) == n
    finally:
        stop.set()
        eng.stop()
    assert not eng.running
