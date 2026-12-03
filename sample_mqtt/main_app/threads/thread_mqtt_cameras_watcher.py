from __future__ import annotations

import json
import threading
import time
from typing import Dict, List, Optional

import paho.mqtt.client as mqtt
from PyQt5 import QtCore

from ..models.camera_config import CameraConfig
from ..models.mqtt_config import mqttConfig, mqtt_client_id
from ..services.mqtt_cameras import (
    build_cameras_topics,
    merge_camera_groups,
    request_cameras_getdevice,
    select_cameras_from_payload,
)


class ThreadMqttCamerasWatcher(QtCore.QThread):
    cameras_updated = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_active = False
        self._client: Optional[mqtt.Client] = None
        self._lock = threading.Lock()
        self._by_topic: Dict[str, List[CameraConfig]] = {}
        self._dirty = False
        self._last_update = 0.0
        self._emit_ready = False

    def stop(self):
        self.is_active = False
        try:
            if self._client:
                self._client.loop_stop()
                self._client.disconnect()
        except Exception:
            pass

    def run(self):
        self.is_active = True
        topics = build_cameras_topics()
        if not topics:
            self.is_active = False
            return
        expected_topics = set(topics)
        started = time.time()

        self._client = mqtt.Client(
            client_id=mqtt_client_id("ds_camera_live"),
            clean_session=True,
        )
        if mqttConfig.username:
            self._client.username_pw_set(mqttConfig.username, mqttConfig.password)

        def on_connect(client: mqtt.Client, userdata, flags, rc):
            if rc == 0:
                for topic in topics:
                    client.subscribe(topic, qos=1)
                request_cameras_getdevice(client)

        def on_message(client: mqtt.Client, userdata, msg):
            try:
                if not msg.payload:
                    cameras: List[CameraConfig] = []
                else:
                    payload = json.loads(msg.payload.decode("utf-8"))
                    cameras = select_cameras_from_payload(payload)
            except Exception:
                return
            with self._lock:
                self._by_topic[msg.topic] = cameras
                self._dirty = True
                self._last_update = time.time()

        self._client.on_connect = on_connect
        self._client.on_message = on_message

        try:
            self._client.connect(mqttConfig.broker, mqttConfig.port, 60)
        except Exception:
            self.is_active = False
            return

        self._client.loop_start()
        while self.is_active:
            time.sleep(0.2)
            emit = None
            with self._lock:
                if not self._dirty:
                    continue
                quiet = time.time() - self._last_update >= 1.0
                seen = set(self._by_topic.keys())
                all_seen = expected_topics.issubset(seen)
                timed_out = time.time() - started >= 15.0
                if not self._emit_ready:
                    if not ((all_seen and quiet) or (timed_out and seen and quiet)):
                        continue
                    self._emit_ready = True
                elif not quiet:
                    continue
                emit = merge_camera_groups(list(self._by_topic.values()))
                self._dirty = False
            if emit is not None:
                self.cameras_updated.emit(emit)
        try:
            self._client.loop_stop()
            self._client.disconnect()
        except Exception:
            pass
