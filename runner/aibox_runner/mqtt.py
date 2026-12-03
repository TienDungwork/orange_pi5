"""MQTT: LiveView metadata publisher (web-demo shape, ARCHITECTURE §6) + `<prefix>/config/changed` listener."""
from __future__ import annotations

import json
import logging
import socket
import time
from typing import Any, Callable

from .protocol import Boxes
from .rules import CameraRules
from .rules.base import ALERT_COLOR

LOG = logging.getLogger("aibox.mqtt")

CLASS_COLORS = {
    "person": "#06b6d4", "car": "#22c55e", "motorbike": "#84cc16", "bicycle": "#a3e635", "bus": "#10b981",
    "truck": "#14b8a6", "fire": "#f97316", "smoke": "#94a3b8", "plate": "#eab308", "face": "#8b5cf6",
}
CLASS_IDS = {c: i for i, c in enumerate(
    ["person", "bicycle", "car", "motorbike", "bus", "truck", "fire", "smoke", "face", "plate"])}


def camera_key(cid: Any) -> Any:
    s = str(cid)
    return int(s) if s.isdigit() else s


class LiveView:
    """Builds metadata payloads. Display-only hysteresis: a track appears once it reached min_conf and stays while
    tracked (even through low-score frames) so boxes do not flicker (zone-guard mqtt_out.py)."""

    def __init__(self, min_conf: float = 0.3, interval_s: float = 0.0):
        self.min_conf = min_conf
        self.interval_s = interval_s
        self._confirmed: dict[str, dict[tuple[str, int], float]] = {}
        self._last: dict[str, float] = {}
        self._was_empty: dict[str, bool] = {}

    def build(self, msg: Boxes, rules: CameraRules | None, now: float | None = None) -> dict[str, Any] | None:
        now = time.monotonic() if now is None else now
        cam = msg.cam
        confirmed = self._confirmed.setdefault(cam, {})
        shown = []
        for o in msg.objs:
            if o.conf >= self.min_conf or o.key in confirmed:
                confirmed[o.key] = now
                shown.append(o)
        for k in [k for k, t in confirmed.items() if now - t > 5.0]:
            del confirmed[k]
        violating = rules.violating() if rules else set()
        alert = any(o.key in violating for o in shown)
        empty = not shown
        if (not alert and now - self._last.get(cam, -1e9) < self.interval_s
                and not (empty and not self._was_empty.get(cam))):
            return None
        self._last[cam] = now
        self._was_empty[cam] = empty
        boxes = []
        for o in shown:
            bad = o.key in violating
            label, id_color = rules.display(o) if rules else (f"{o.cls} {o.track}", None)
            box = {
                "x": round(o.x, 5), "y": round(o.y, 5), "w": round(o.w, 5), "h": round(o.h, 5),
                "label": label,
                "confidence": round(o.conf, 3),
                "class_id": CLASS_IDS.get(o.cls, 99),
                # a rule violation is always red; otherwise the face identity colour, else the class colour
                "color": ALERT_COLOR if bad else (id_color or CLASS_COLORS.get(o.cls, "#a855f7")),
                "track_id": o.track,
            }
            ident = rules.identity(o) if rules and rules.face_rules else None
            if ident:  # for the web: status known|stranger, category staff|vip|blacklist, employee id
                box["identity"] = {k: ident.get(k) for k in ("status", "category", "employee_id", "name") if ident.get(k)}
            boxes.append(box)
        texts = [{"x": 0.01, "y": 0.05 + 0.05 * i, "text": t, "color": "#ffffff", "bgColor": "#00000099"}
                 for i, t in enumerate(rules.texts() if rules else [])]
        return {
            "camera_id": camera_key(cam),
            "timestamp": msg.ts / 1000.0,
            "event_type": "aibox",
            "bounding_boxes": boxes,
            "polygons": rules.shapes() if rules else [],
            "texts": texts,
            "labels": sorted({o.cls for o in shown}),
            "alert": alert,
        }


class MqttBus:
    def __init__(self, host: str, port: int, *, username: str | None, password: str | None, prefix: str = "aibox",
                 on_config_changed: Callable[[], None] | None = None, enabled: bool = True):
        self.host, self.port = host, port
        self.username, self.password = username, password
        self.prefix = prefix
        self.on_config_changed = on_config_changed
        self.enabled = enabled
        self.client = None
        self.connected = False
        self.published = 0
        self.dropped = 0

    def metadata_topic(self, camera_id: Any) -> str:
        return f"{self.prefix}/camera/{camera_id}/metadata"

    def start(self) -> None:
        if not self.enabled:
            return
        import paho.mqtt.client as mqtt

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"aibox-runner-{socket.gethostname()}",
                                  protocol=mqtt.MQTTv311)
        if self.username:
            self.client.username_pw_set(self.username, self.password or "")
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 30)
        # connect_async + loop_start: keeps retrying in the background while the broker is down
        self.client.connect_async(self.host, self.port, 30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        if getattr(reason_code, "is_failure", False):
            LOG.error("MQTT connect refused: %s", reason_code)
            return
        self.connected = True
        LOG.info("MQTT connected to %s:%s", self.host, self.port)
        client.subscribe(f"{self.prefix}/config/changed", qos=1)

    def _on_disconnect(self, *args) -> None:
        if self.connected:
            LOG.warning("MQTT disconnected")
        self.connected = False

    def _on_message(self, client, userdata, msg) -> None:
        if msg.topic.endswith("/config/changed") and self.on_config_changed:
            LOG.info("config changed notification")
            self.on_config_changed()

    def publish_json(self, topic: str, payload: dict[str, Any], qos: int = 0) -> None:
        if self.client is None:
            return
        info = self.client.publish(topic, json.dumps(payload, ensure_ascii=False, separators=(",", ":")), qos=qos)
        if int(info.rc) == 0:
            self.published += 1
        else:
            self.dropped += 1

    def close(self) -> None:
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()
            self.client = None
