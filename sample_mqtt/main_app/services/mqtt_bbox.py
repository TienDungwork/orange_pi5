from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional

import paho.mqtt.client as mqtt

from ..models.camera_config import CameraConfig
from ..models.mqtt_config import mqttConfig, mqtt_client_id

_client_lock = threading.Lock()
_client: Optional[mqtt.Client] = None
_last_connect_attempt = 0.0
_CONNECT_RETRY_INTERVAL = 1.0
_state_lock = threading.Lock()
_active_bbox_cameras: set[str] = set()
# Keep last non-empty bbox briefly so PGIE interval / brief track gaps don't blink FE.
_EMPTY_BBOX_HOLD_SECONDS = float(os.getenv("DS_BBOX_EMPTY_HOLD_SEC", "0.1"))
_last_nonempty_bbox_ts: dict[str, float] = {}
_last_nonempty_items: dict[str, list[tuple[int, list]]] = {}
_last_nonempty_shape: dict[str, tuple[int, int]] = {}
_labels_lock = threading.Lock()
_labels_cache: Optional[dict[int, str]] = None
_bbox_stats_enabled = os.getenv("DS_BBOX_STATS", "0") == "1"


@dataclass(slots=True)
class BBoxPublishJob:
    camera_code: str
    frame_shape: tuple[int, int]
    tracked_items: list[tuple[int, list]]
    timestamp: float


def _get_client() -> Optional[mqtt.Client]:
    global _client, _last_connect_attempt
    with _client_lock:
        if _client is not None:
            return _client

        now = time.time()
        if now - _last_connect_attempt < _CONNECT_RETRY_INTERVAL:
            return None
        _last_connect_attempt = now

        c: Optional[mqtt.Client] = None
        try:
            c = mqtt.Client(
                client_id=mqtt_client_id("ds_bbox_publisher"),
                clean_session=True,
            )
            c.reconnect_delay_set(min_delay=1, max_delay=5)
            if mqttConfig.username:
                c.username_pw_set(mqttConfig.username, mqttConfig.password)
            c.connect(mqttConfig.broker, mqttConfig.port, 60)
            c.loop_start()
            _client = c
            return c
        except Exception:
            try:
                if c is not None:
                    c.loop_stop()
                    c.disconnect()
            except Exception:
                pass
            return None


def _close_client() -> None:
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.loop_stop()
                _client.disconnect()
            except Exception:
                pass
        _client = None


def _normalize_bbox(bbox, frame_width: int, frame_height: int):
    x1, y1, x2, y2 = bbox
    if frame_width <= 0 or frame_height <= 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        max(0.0, min(1.0, x1 / frame_width)),
        max(0.0, min(1.0, y1 / frame_height)),
        max(0.0, min(1.0, x2 / frame_width)),
        max(0.0, min(1.0, y2 / frame_height)),
    )


def _get_label_map() -> dict[int, str]:
    global _labels_cache
    with _labels_lock:
        if _labels_cache is not None:
            return _labels_cache

        labels: dict[int, str] = {}
        try:
            with open("resources/ds/labels.txt", "r", encoding="utf-8") as file:
                for index, line in enumerate(file):
                    label = line.strip()
                    if label:
                        labels[index] = label
        except OSError:
            labels = {}

        _labels_cache = labels
        return _labels_cache


class BBoxPublisher:
    def __init__(self):
        self._active = False
        self._latest_by_camera: dict[str, BBoxPublishJob] = {}
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._enqueued = 0
        self._published = 0
        self._skipped = 0
        self._dropped = 0
        self._last_stat_ts = time.time()

    def start(self) -> None:
        with self._lock:
            if self._active:
                return
            self._active = True
            self._latest_by_camera = {}
            self._wakeup.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="bbox-mqtt-publisher",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        thread: Optional[threading.Thread]
        with self._lock:
            self._active = False
            self._latest_by_camera.clear()
            thread = self._thread
            self._thread = None
        self._wakeup.set()
        if thread is not None:
            thread.join(timeout=max(timeout, 0.1))
        _close_client()

    def is_running(self) -> bool:
        with self._lock:
            return self._active

    def enqueue(self, job: BBoxPublishJob) -> bool:
        if not job.camera_code:
            return False
        with self._lock:
            if not self._active:
                return False
            if job.camera_code in self._latest_by_camera:
                self._dropped += 1
            self._latest_by_camera[job.camera_code] = job
            self._enqueued += 1
        self._wakeup.set()
        return True

    def _publish_one(self, client: mqtt.Client, job: BBoxPublishJob) -> Optional[bool]:
        camera_code = job.camera_code
        if not camera_code:
            return None

        height, width = job.frame_shape
        label_map = _get_label_map()

        detections = []
        for object_id, bbox in job.tracked_items:
            if not bbox or len(bbox) < 6:
                continue
            x1, y1, x2, y2, confidence, class_id = bbox[:6]
            class_id = int(class_id)
            nx1, ny1, nx2, ny2 = _normalize_bbox(
                (float(x1), float(y1), float(x2), float(y2)), width, height
            )
            label = label_map.get(class_id, str(class_id))
            detections.append({
                "id": f"obj_{object_id}",
                "class": label,
                "confidence": round(float(confidence), 2),
                "bbox": [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)],
                "color": "#00ff00",
                "label": label.upper() if label else mqttConfig.ai_module,
            })

        with _state_lock:
            had_active_bbox = camera_code in _active_bbox_cameras

        if not detections and not had_active_bbox:
            return None

        topic = mqttConfig.bbox_topic_template.format(camera_code=camera_code)
        message = {
            "camera_code": camera_code,
            "ai_modules": mqttConfig.ai_module,
            "timestamp": job.timestamp,
            "detections": detections,
        }

        try:
            info = client.publish(topic, json.dumps(message, ensure_ascii=False), qos=0)
        except Exception as e:
            print(f"Error publishing bbox MQTT message: {e}")
            return False

        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            return False

        with _state_lock:
            if detections:
                _active_bbox_cameras.add(camera_code)
            else:
                _active_bbox_cameras.discard(camera_code)
        return True

    def _run(self) -> None:
        client: Optional[mqtt.Client] = None
        while True:
            self._wakeup.wait(timeout=0.5)
            self._wakeup.clear()

            with self._lock:
                if not self._active:
                    break
                if not self._latest_by_camera:
                    self._print_stats_if_needed()
                    continue
                pending = self._latest_by_camera
                self._latest_by_camera = {}

            if client is None:
                client = _get_client()

            if client is None:
                self._skipped += len(pending)
                self._print_stats_if_needed()
                continue

            for job in pending.values():
                success = self._publish_one(client, job)
                if success is True:
                    self._published += 1
                elif success is None:
                    self._skipped += 1
                else:
                    self._skipped += 1
                    client = None
                    _close_client()
                    break

            self._print_stats_if_needed()

    def _print_stats_if_needed(self) -> None:
        if not _bbox_stats_enabled:
            return
        now = time.time()
        if now - self._last_stat_ts >= 1.0:
            print(
                "BBOX_MQTT_STATS "
                f"enq={self._enqueued} pub={self._published} "
                f"skip={self._skipped} drop={self._dropped}"
            )
            self._enqueued = 0
            self._published = 0
            self._skipped = 0
            self._dropped = 0
            self._last_stat_ts = now


_bbox_publisher = BBoxPublisher()


def start_bbox_publisher() -> None:
    _bbox_publisher.start()


def stop_bbox_publisher() -> None:
    _bbox_publisher.stop()


def clear_bboxes_for_cameras(camera_codes) -> None:
    for camera_code in camera_codes or []:
        camera_code = str(camera_code or "").strip()
        if not camera_code:
            continue
        with _state_lock:
            _last_nonempty_bbox_ts.pop(camera_code, None)
            _last_nonempty_items.pop(camera_code, None)
            _last_nonempty_shape.pop(camera_code, None)
            _active_bbox_cameras.discard(camera_code)
        job = BBoxPublishJob(
            camera_code=camera_code,
            frame_shape=(1, 1),
            tracked_items=[],
            timestamp=time.time(),
        )
        _bbox_publisher.enqueue(job)


def publish_bboxes(
    camera: CameraConfig,
    tracked_dict: Dict[int, list],
    frame_shape,
    *,
    hold_if_empty: bool = True,
) -> None:
    if not camera or not camera.code:
        return
    if frame_shape is None or len(frame_shape) < 2:
        return

    try:
        height, width = int(frame_shape[0]), int(frame_shape[1])
    except (TypeError, ValueError):
        return

    camera_code = str(camera.code)
    tracked_items = []
    for object_id, bbox in (tracked_dict or {}).items():
        if bbox and len(bbox) >= 6:
            tracked_items.append((int(object_id), list(bbox[:6])))

    now = time.time()
    with _state_lock:
        if tracked_items:
            _last_nonempty_bbox_ts[camera_code] = now
            _last_nonempty_items[camera_code] = tracked_items
            _last_nonempty_shape[camera_code] = (height, width)
        elif hold_if_empty:
            last_ts = _last_nonempty_bbox_ts.get(camera_code)
            if last_ts is not None and (now - last_ts) < _EMPTY_BBOX_HOLD_SECONDS:
                tracked_items = list(_last_nonempty_items.get(camera_code) or [])
                held_shape = _last_nonempty_shape.get(camera_code)
                if held_shape is not None:
                    height, width = held_shape
            else:
                _last_nonempty_bbox_ts.pop(camera_code, None)
                _last_nonempty_items.pop(camera_code, None)
                _last_nonempty_shape.pop(camera_code, None)
                if camera_code not in _active_bbox_cameras:
                    return
        else:
            _last_nonempty_bbox_ts.pop(camera_code, None)
            _last_nonempty_items.pop(camera_code, None)
            _last_nonempty_shape.pop(camera_code, None)
            if camera_code not in _active_bbox_cameras:
                return

    job = BBoxPublishJob(
        camera_code=camera_code,
        frame_shape=(height, width),
        tracked_items=tracked_items,
        timestamp=now,
    )
    _bbox_publisher.enqueue(job)
