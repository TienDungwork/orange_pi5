import json

import httpx
import pytest

from aibox_runner.api import ApiClient, ApiError
from aibox_runner.config import Settings, read_env_file


def make_api(handler, **kw):
    return ApiClient("http://api", transport=httpx.MockTransport(handler), **kw)


def test_login_and_relogin_on_401():
    calls = []
    tokens = iter(["t1", "t2"])

    def handler(req: httpx.Request):
        calls.append((req.method, req.url.path, req.headers.get("authorization")))
        if req.url.path == "/api/v1/auth/login":
            body = json.loads(req.content)
            assert body == {"username": "ai-worker", "password": "pw"}
            return httpx.Response(200, json={"access_token": next(tokens), "token_type": "bearer"})
        if req.headers["authorization"] == "Bearer t1":
            return httpx.Response(401)
        return httpx.Response(200, json={"version": 7, "cameras": [], "rules": []})

    api = make_api(handler, username="ai-worker", password="pw")
    assert api.get_config()["version"] == 7
    assert [c[1] for c in calls] == ["/api/v1/auth/login", "/api/v1/runtime/config", "/api/v1/auth/login",
                                     "/api/v1/runtime/config"]


def test_static_token_and_errors():
    def handler(req):
        assert req.headers["authorization"] == "Bearer static"
        if req.url.path == "/api/v1/events":
            return httpx.Response(422, json={"detail": "bad"})
        if req.url.path == "/api/v1/runtime/status":
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"id": 1, "image_base64": "AA=="}]})

    api = make_api(handler, token="static")
    with pytest.raises(ApiError) as e:
        api.post_event({})
    assert e.value.status_code == 422 and not e.value.retryable
    with pytest.raises(ApiError) as e:
        api.post_status({})
    assert e.value.retryable
    assert api.pending_faces() == [{"id": 1, "image_base64": "AA=="}]  # {data: [...]} envelope


def test_network_error_is_retryable():
    def handler(req):
        raise httpx.ConnectError("refused")
    with pytest.raises(ApiError) as e:
        make_api(handler, token="x").get_config()
    assert e.value.status_code is None and e.value.retryable


def test_settings_from_env_file(tmp_path):
    env = tmp_path / "aibox.env"
    env.write_text("# comment\nAIBOX_API_URL=http://10.0.0.1:8000/\nAI_WORKER_USERNAME=ai-worker\n"
                   "AI_WORKER_PASSWORD='s3cret'\nAIBOX_MQTT_PORT=1884\nMQTT_USERNAME=aibox\nMQTT_PASSWORD=\"m p\"\n"
                   "MQTT_TOPIC_PREFIX=box1\nAIBOX_ENGINE_BIN=/opt/aibox/engine/build/aibox-engine\n"
                   "AIBOX_MODELS_DIR=/var/lib/aibox/models\nexport AIBOX_SPOOL_DIR=/tmp/spool\n")
    assert read_env_file(env)["AI_WORKER_PASSWORD"] == "s3cret"
    s = Settings.load(["--env-file", str(env)], environ={"AIBOX_MQTT_HOST": "broker"})
    assert s.api_url == "http://10.0.0.1:8000" and s.username == "ai-worker" and s.password == "s3cret"
    assert (s.mqtt_host, s.mqtt_port, s.mqtt_user, s.mqtt_pass) == ("broker", 1884, "aibox", "m p")
    assert s.topic_prefix == "box1" and s.engine_cmd == ["/opt/aibox/engine/build/aibox-engine"]
    assert s.spool_dir == "/tmp/spool" and s.models_dir == "/var/lib/aibox/models"
    s2 = Settings.load(["--env-file", str(env), "--engine-cmd", "python tools/fake_engine.py", "--no-mqtt"], environ={})
    assert s2.engine_cmd == ["python", "tools/fake_engine.py"] and not s2.mqtt_enabled


def test_face_enroller_payload(tmp_path):
    from aibox_runner.faces import FaceEnroller
    from aibox_runner.protocol import EmbedResult

    img = tmp_path / "f.jpg"
    img.write_bytes(b"\xff\xd8fake")
    posted = []

    class Api:
        def pending_faces(self):
            return [{"id": 5, "employee_id": 1, "image_url": "/storage/x.jpg", "image_path": str(img), "status": "pending"},
                    {"id": 6, "employee_id": 1, "image_url": None, "image_path": str(tmp_path / "missing.jpg")},
                    {"id": 7, "employee_id": 2, "image_path": str(img)}]

        def post_face_embeddings(self, items):
            posted.append(items)

    class Eng:
        def request(self, cmd, timeout):
            assert cmd["cmd"] == "embed" and cmd["model"] == "face_emb"
            if cmd["req"] == "face-5":
                return EmbedResult(req=cmd["req"], ok=True, vec=[0.6, 0.8])
            return EmbedResult(req=cmd["req"], ok=False, error="no_face")

    n = FaceEnroller(Api(), Eng(), str(tmp_path / "snap")).run_once("face_emb")
    assert n == 3
    assert posted[0] == [
        {"face_id": 5, "status": "ok", "embedding": [0.6, 0.8], "error": None},
        {"face_id": 6, "status": "error", "embedding": None, "error": "image not available"},
        {"face_id": 7, "embedding": None, "error": "no_face", "status": "no_face"},
    ]
    assert img.exists()  # the API's original photo is never deleted
