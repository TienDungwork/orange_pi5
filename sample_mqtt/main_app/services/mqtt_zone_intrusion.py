from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional
from urllib.request import Request, urlopen

import cv2
import paho.mqtt.client as mqtt

from ..helpers.event_log import log_published_event
from ..models.camera_config import CameraConfig
from ..models.mqtt_config import mqttConfig, mqtt_client_id

_client_lock = threading.Lock()
_client: Optional[mqtt.Client] = None
_connected = False


@dataclass(slots=True)
class ZoneIntrusionJob:
    camera: CameraConfig
    camera_key: str
    event_ts: float
    zone_id: Optional[str]
    zone_name: Optional[str]
    direction: str
    entity_id: str
    frame_rgba: object | None
    contours: list
    bboxes: list[tuple[int, int, int, int]]
    on_success: Optional[Callable[[str, float], None]] = None


class ZoneIntrusionPublisher:
    def __init__(self, max_queue_size: int = 64):
        self._queue: queue.Queue[ZoneIntrusionJob] = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="zone-intrusion-publisher",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(timeout, 0.1))
            if thread.is_alive():
                return
        self._thread = None

    def enqueue(self, job: ZoneIntrusionJob) -> bool:
        if self._stop_event.is_set():
            return False
        thread = self._thread
        if thread is None or not thread.is_alive():
            return False
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._handle_job(job)
            finally:
                self._queue.task_done()

    def _handle_job(self, job: ZoneIntrusionJob) -> None:
        if not job.camera or not job.camera.code:
            return
        frame_bgr = None
        if job.frame_rgba is not None:
            try:
                frame_bgr = cv2.cvtColor(job.frame_rgba, cv2.COLOR_RGBA2BGR)
                for contour in job.contours:
                    pts = contour.reshape(-1, 2).astype("int32")
                    cv2.polylines(frame_bgr, [pts], True, (0, 0, 255), 2)
                for x1, y1, x2, y2 in job.bboxes:
                    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            except Exception:
                frame_bgr = None

        snapshot_url = upload_frame_to_storage(frame_bgr, job.camera.code) if frame_bgr is not None else None
        if not snapshot_url:
            return

        event_ok = publish_zone_intrusion_event(
            job.camera,
            zone_id=job.zone_id,
            zone_name=job.zone_name,
            direction=job.direction,
            entity_id=job.entity_id,
            snapshot_url=snapshot_url,
        )
        if event_ok and job.on_success is not None:
            job.on_success(job.camera_key, job.event_ts)


def _on_connect(client, userdata, flags, rc):
    global _connected
    _connected = rc == 0


def _on_disconnect(client, userdata, rc):
    global _connected
    _connected = False


def _get_client() -> Optional[mqtt.Client]:
    global _client, _connected
    with _client_lock:
        if _client is not None and _connected:
            return _client
        if _client is not None:
            try:
                _client.loop_stop()
                _client.disconnect()
            except Exception:
                pass
            _client = None
            _connected = False
        try:
            c = mqtt.Client(
                client_id=mqtt_client_id("zone_intrusion"),
                clean_session=True,
            )
            c.on_connect = _on_connect
            c.on_disconnect = _on_disconnect
            if mqttConfig.username:
                c.username_pw_set(mqttConfig.username, mqttConfig.password)
            c.connect(mqttConfig.broker, mqttConfig.port, 60)
            c.loop_start()
            deadline = time.time() + 3.0
            while not _connected and time.time() < deadline:
                time.sleep(0.05)
            if not _connected:
                return None
            _client = c
            return c
        except Exception:
            return None


def upload_frame_to_storage(frame_bgr, camera_code: str, *, quality: int = 85) -> Optional[str]:
    storage_api_url = (getattr(mqttConfig, "storage_api_url", "") or "").strip()
    storage_category = (getattr(mqttConfig, "storage_category", "events") or "events").strip()
    if not storage_api_url or frame_bgr is None or not camera_code:
        return None
    try:
        ret, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ret:
            return None
        content = buf.tobytes()
        filename = f"{uuid.uuid4().hex}.jpg"
        boundary = "----storageboundary"
        parts: list[bytes] = []
        for name, value in {"camera_id": str(camera_code), "category": storage_category}.items():
            parts += [
                f"--{boundary}".encode(),
                f'Content-Disposition: form-data; name="{name}"'.encode(),
                b"",
                value.encode(),
            ]
        parts += [
            f"--{boundary}".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{filename}"'.encode(),
            b"Content-Type: image/jpeg",
            b"",
            content,
            f"--{boundary}--".encode(),
            b"",
        ]
        body = b"\r\n".join(parts)
        req = Request(f"{storage_api_url.rstrip('/')}/upload/file", data=body)
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        req.add_header("Content-Length", str(len(body)))
        with urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())

        for key in ("url", "file_url", "snapshot_url", "object_key", "path"):
            v = data.get(key)
            if v:
                return str(v)
        return None
    except Exception:
        return None


def publish_zone_intrusion_event(
    camera: CameraConfig,
    *,
    zone_id: Optional[str],
    zone_name: Optional[str],
    direction: str,
    entity_id: str,
    snapshot_url: Optional[str],
) -> bool:
    if not camera or not camera.code or not camera.id:
        return False
    if not zone_id or not zone_name:
        return False
    direction_norm = (direction or "").strip().upper()
    if direction_norm not in ("IN", "OUT"):
        direction_norm = "IN"

    client = _get_client()
    if client is None:
        return False

    body = {
        "ai_modules": mqttConfig.ai_module,
        "camera_id": str(camera.id),
        "camera_code": str(camera.code),
        "event_time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "entity_type": "PERSON",
        "entity_id": entity_id,
        "snapshot_url": snapshot_url,
        "payload": {
            "zone_id": zone_id,
            "zone_name": zone_name,
            "direction": direction_norm,
        },
    }
    topic = mqttConfig.zone_flow_events_topic
    try:
        info = client.publish(topic, json.dumps(body, ensure_ascii=False), qos=1)
        info.wait_for_publish(timeout=2.0)
        ok = info.rc == mqtt.MQTT_ERR_SUCCESS
        if ok:
            log_published_event(topic=topic, body=body)
        return ok
    except Exception:
        return False
