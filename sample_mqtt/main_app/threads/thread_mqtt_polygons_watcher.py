from __future__ import annotations

import json
import re
import threading
import time
from typing import Dict, List, Optional

import paho.mqtt.client as mqtt
from PyQt5 import QtCore

from ..models import CameraConfig
from ..models.mqtt_config import mqttConfig, mqtt_client_id
from ..services import mqtt_polygons as polygon_service


class ThreadMqttPolygonsWatcher(QtCore.QThread):
    polygons_updated = QtCore.pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        camera_configs_by_key: Optional[Dict[str, CameraConfig]] = None,
        zones_by_key: Optional[Dict[str, List[dict]]] = None,
        lock: Optional[threading.Lock] = None,
    ):
        super().__init__(parent)
        self.camera_configs_by_key = camera_configs_by_key if camera_configs_by_key is not None else {}
        self.zones_by_key = zones_by_key if zones_by_key is not None else {}
        self._lock = lock or threading.Lock()
        self.is_active = False
        self._client: Optional[mqtt.Client] = None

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
        topic = mqttConfig.polygons_topic
        topic_sub = re.sub(r"\{[^}]+\}", "+", topic) if "{" in topic and "}" in topic else topic
        direction_lines_by_camera: Dict[str, List[dict]] = {}

        self._client = mqtt.Client(
            client_id=mqtt_client_id("ds_polygon_live"),
            clean_session=True,
        )
        if mqttConfig.username:
            self._client.username_pw_set(mqttConfig.username, mqttConfig.password)

        def on_connect(client: mqtt.Client, userdata, flags, rc):
            if rc == 0:
                client.subscribe(topic_sub, qos=1)
                client.subscribe(f"{topic_sub}/lines", qos=1)

        def on_message(client: mqtt.Client, userdata, msg):
            try:
                if not msg.payload:
                    return
                camera_code = polygon_service._extract_camera_code(msg.topic)
                if not camera_code:
                    return
                payload = json.loads(msg.payload.decode("utf-8"))

                with self._lock:
                    if str(msg.topic).endswith("/lines"):
                        direction_lines_by_camera[camera_code] = (
                            polygon_service.parse_direction_lines_payload(payload)
                        )
                        current_zones = self.zones_by_key.get(camera_code)
                        if current_zones is None:
                            return
                        zones_for_camera = list(current_zones)
                    else:
                        zones_for_camera = polygon_service.parse_ai_zones_payload(payload)

                    lines = direction_lines_by_camera.get(camera_code)
                    if lines is not None:
                        zones_for_camera = polygon_service.attach_direction_lines(
                            zones_for_camera,
                            lines,
                        )

                    self.zones_by_key[camera_code] = zones_for_camera
                    stripped_code = str(camera_code).strip("_-")
                    if stripped_code:
                        self.zones_by_key[stripped_code] = zones_for_camera

                    cam = self.camera_configs_by_key.get(camera_code)
                    if not cam:
                        cam = self.camera_configs_by_key.get(stripped_code)
                    if cam:
                        cam.zones = zones_for_camera
                        cam.polygon = zones_for_camera[0]["polygon"] if zones_for_camera else None
                        cam.zone_id = zones_for_camera[0].get("zone_id") if zones_for_camera else None
                        cam.zone_name = zones_for_camera[0].get("zone_name") if zones_for_camera else None

                self.polygons_updated.emit(str(camera_code))
            except Exception:
                return

        self._client.on_connect = on_connect
        self._client.on_message = on_message

        try:
            self._client.connect(mqttConfig.broker, mqttConfig.port, 60)
        except Exception:
            self.is_active = False
            return

        self._client.loop_start()
        while self.is_active:
            time.sleep(0.5)
        try:
            self._client.loop_stop()
            self._client.disconnect()
        except Exception:
            pass
