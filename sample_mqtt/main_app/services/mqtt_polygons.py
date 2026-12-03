from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional

import paho.mqtt.client as mqtt

from ..models.mqtt_config import mqttConfig, mqtt_client_id


def _normalize_ai_modules(raw_modules: Any) -> List[str]:
    mods: List[Any] = []
    if isinstance(raw_modules, list):
        mods = raw_modules
    elif isinstance(raw_modules, str):
        value = raw_modules.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    mods = parsed
                else:
                    mods = [value]
            except Exception:
                mods = [value]
        else:
            mods = [value]
    elif raw_modules is not None:
        mods = [raw_modules]
    return [str(m or "").strip().upper() for m in mods if str(m or "").strip()]


def _extract_camera_code(msg_topic: str) -> str | None:
    parts = [p for p in str(msg_topic or "").split("/") if p]
    if len(parts) < 2:
        return None
    leaf = parts[-1]
    if leaf == "lines" and len(parts) >= 3 and parts[-2] == "ai_zones":
        value = str(parts[-3] or "").strip()
        return value or None
    if leaf in ("ai_zones", "zones"):
        value = str(parts[-2] or "").strip()
        return value or None
    if len(parts) >= 3 and leaf == "ai_zones":
        value = str(parts[-2] or "").strip()
        return value or None
    return None


def _zone_matches_module(zone: dict) -> bool:
    ai_modules = _normalize_ai_modules(
        zone.get("ai_modules") or zone.get("aiModules")
    )
    if not ai_modules:
        return True
    module = mqttConfig.ai_module
    if module in ai_modules:
        return True
    # PLATE pipeline: BE tags ROI polygons as ZONE
    if module == "PLATE" and "ZONE" in ai_modules:
        return True
    return False


def _to_point(p) -> list | None:
    try:
        if isinstance(p, dict):
            x = p.get("x", p.get("X"))
            y = p.get("y", p.get("Y"))
            if x is not None and y is not None:
                return [float(x), float(y)]
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            return [float(p[0]), float(p[1])]
    except (ValueError, TypeError):
        pass
    return None


def _extract_points(zone: dict) -> list | None:
    if not isinstance(zone, dict):
        return None
    for key in ("points", "polygon", "active_area", "area"):
        raw = zone.get(key)
        if isinstance(raw, list):
            pts = [_to_point(p) for p in raw]
            pts = [p for p in pts if p is not None]
            if len(pts) >= 3:
                return pts
        if isinstance(raw, dict):
            for sub_key in ("points", "active_area", "area"):
                sub = raw.get(sub_key)
                if isinstance(sub, list):
                    pts = [_to_point(p) for p in sub]
                    pts = [p for p in pts if p is not None]
                    if len(pts) >= 3:
                        return pts
    return None


def _raw_zones_from_payload(payload: Any) -> list:
    if not isinstance(payload, dict):
        return []
    for key in ("ai_zones", "zones"):
        raw = payload.get(key)
        if isinstance(raw, list):
            return raw
    zone = payload.get("zone")
    if isinstance(zone, dict):
        return [zone]
    return []


def _extract_direction_line(raw_line: dict) -> dict | None:
    if not isinstance(raw_line, dict):
        return None
    line = raw_line.get("line")
    raw_points = line.get("points") if isinstance(line, dict) else None
    if not isinstance(raw_points, list):
        return None
    points = [_to_point(point) for point in raw_points]
    points = [point for point in points if point is not None]
    if len(points) != 2:
        return None
    raw_vector = raw_line.get("direction_vector") or raw_line.get("directionVector")
    if not isinstance(raw_vector, (list, tuple)) or len(raw_vector) < 2:
        return None
    try:
        direction_vector = [float(raw_vector[0]), float(raw_vector[1])]
    except (TypeError, ValueError):
        return None
    if direction_vector[0] == 0.0 and direction_vector[1] == 0.0:
        return None
    return {
        "line_id": str(raw_line.get("id") or raw_line.get("code") or ""),
        "line_name": str(raw_line.get("name") or raw_line.get("code") or ""),
        "line_points": points,
        "direction_vector": direction_vector,
    }


def parse_direction_lines_payload(payload: Any) -> List[dict]:
    if not isinstance(payload, dict):
        return []
    raw_lines: list = []
    lines = payload.get("lines")
    if isinstance(lines, list):
        raw_lines.extend(lines)
    for zone in _raw_zones_from_payload(payload):
        if isinstance(zone, dict) and zone.get("line"):
            raw_lines.append(zone)

    parsed: List[dict] = []
    seen: set[tuple] = set()
    for raw_line in raw_lines:
        if not isinstance(raw_line, dict):
            continue
        if not raw_line.get("is_active", True) or not _zone_matches_module(raw_line):
            continue
        line = _extract_direction_line(raw_line)
        if not line:
            continue
        key = (
            tuple(tuple(point) for point in line["line_points"]),
            tuple(line["direction_vector"]),
        )
        if key in seen:
            continue
        seen.add(key)
        parsed.append(line)
    return parsed


def attach_direction_lines(zones: List[dict], lines: List[dict]) -> List[dict]:
    attached: List[dict] = []
    for zone in zones or []:
        if not isinstance(zone, dict):
            continue
        updated = dict(zone)
        updated["direction_lines"] = list(lines or [])
        attached.append(updated)
    return attached


def parse_ai_zones_payload(payload: Any) -> List[dict]:
    zones_for_camera: List[dict] = []
    direction_lines = parse_direction_lines_payload(payload)
    for z in _raw_zones_from_payload(payload):
        if not isinstance(z, dict):
            continue
        if not z.get("is_active", True):
            continue
        if not _zone_matches_module(z):
            continue
        if _extract_direction_line(z):
            continue
        pts = _extract_points(z)
        if not pts:
            continue
        zone_id = z.get("id") or z.get("zone_id") or z.get("code")
        zone_name = z.get("name") or z.get("zone_name") or z.get("code")
        if zone_id is not None:
            zone_id = str(zone_id)
        if zone_name is not None:
            zone_name = str(zone_name)
        zones_for_camera.append({
            "polygon": pts,
            "zone_id": zone_id,
            "zone_name": zone_name,
        })
    return attach_direction_lines(zones_for_camera, direction_lines)


def load_polygons_from_mqtt(
    camera_codes: Optional[List[str]] = None,
) -> Dict[str, List[dict]]:
    topic = mqttConfig.polygons_topic
    topic_sub = topic
    if "{" in topic_sub and "}" in topic_sub:
        topic_sub = re.sub(r"\{[^}]+\}", "+", topic_sub)

    polygons: Dict[str, List[dict]] = {}
    direction_lines: Dict[str, List[dict]] = {}
    message_event = threading.Event()
    connect_error: Dict[str, str] = {}
    wanted = {str(c).strip() for c in (camera_codes or []) if str(c).strip()}

    def on_connect(client: mqtt.Client, userdata, flags, rc):
        if rc != 0:
            connect_error["error"] = f"MQTT connect failed rc={rc}"
            message_event.set()
            return
        if wanted:
            for code in wanted:
                concrete = mqttConfig.polygons_topic.format(camera_code=code)
                client.subscribe(concrete, qos=1)
                client.subscribe(f"{concrete}/lines", qos=1)
        else:
            client.subscribe(topic_sub, qos=1)
            client.subscribe(f"{topic_sub}/lines", qos=1)

    def on_message(client: mqtt.Client, userdata, msg):
        try:
            if not msg.payload:
                return
            camera_code = _extract_camera_code(msg.topic)
            if not camera_code:
                return
            if wanted and camera_code not in wanted:
                return

            payload = json.loads(msg.payload.decode("utf-8"))
            if str(msg.topic).endswith("/lines"):
                lines = parse_direction_lines_payload(payload)
                direction_lines[camera_code] = lines
                if camera_code in polygons:
                    polygons[camera_code] = attach_direction_lines(
                        polygons[camera_code],
                        lines,
                    )
            else:
                zones_for_camera = parse_ai_zones_payload(payload)
                lines = direction_lines.get(camera_code)
                if lines is not None:
                    zones_for_camera = attach_direction_lines(zones_for_camera, lines)
                if zones_for_camera:
                    polygons[camera_code] = zones_for_camera
                elif camera_code in polygons:
                    polygons[camera_code] = []
        except Exception:
            pass
        finally:
            message_event.set()

    client = mqtt.Client(
        client_id=mqtt_client_id("ds_polygon_loader"),
        clean_session=True,
    )
    client.on_connect = on_connect
    client.on_message = on_message

    if mqttConfig.username:
        client.username_pw_set(mqttConfig.username, mqttConfig.password)

    try:
        client.connect(mqttConfig.broker, mqttConfig.port, 60)
    except Exception:
        return {}

    client.loop_start()
    wait_seconds = 10.0 if wanted else 30.0
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        if wanted and wanted.issubset(set(polygons.keys())):
            break
        if not message_event.wait(timeout=min(remaining, 2.0)):
            if wanted and polygons:
                break
            continue
        message_event.clear()
    client.loop_stop()
    client.disconnect()

    if connect_error:
        return {}

    return polygons
