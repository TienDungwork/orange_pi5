from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlunparse

import paho.mqtt.client as mqtt

from ..models.camera_config import CameraConfig
from ..models.mqtt_config import mqttConfig, mqtt_client_id
from .mqtt_polygons import load_polygons_from_mqtt


def configured_zone_ids() -> List[int]:
    zone_ids = [int(zone_id) for zone_id in getattr(mqttConfig, "zone_ids", []) or []]
    if zone_ids:
        return zone_ids
    if mqttConfig.zone_id:
        return [int(mqttConfig.zone_id)]
    return []


def build_cameras_topics() -> List[str]:
    return [
        mqttConfig.cameras_topic_template.format(zone_id=zone_id)
        for zone_id in configured_zone_ids()
    ]


def build_cameras_topic() -> str:
    topics = build_cameras_topics()
    return topics[0] if topics else mqttConfig.cameras_topic_template.format(zone_id=mqttConfig.zone_id)


def request_cameras_getdevice(client: mqtt.Client) -> None:
    for zone_id in configured_zone_ids():
        topic = mqttConfig.cameras_getdevice_topic_template.format(zone_id=zone_id)
        body = json.dumps({"zone_id": int(zone_id)}, ensure_ascii=False)
        try:
            client.publish(topic, body, qos=1, retain=False)
        except Exception:
            pass


def merge_camera_groups(groups: List[List[CameraConfig]]) -> List[CameraConfig]:
    merged: List[CameraConfig] = []
    seen: set[str] = set()
    for group in groups:
        for cam in group:
            key = str(cam.id or cam.code or cam.name or "").strip()
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            cam.index = len(merged)
            merged.append(cam)
    return merged


def _normalize_ai_modules(raw_modules: Any) -> List[str]:
    mods: List[Any] = []
    if isinstance(raw_modules, list):
        mods = raw_modules
    elif isinstance(raw_modules, str):
        value = raw_modules.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = json.loads(value)
                mods = parsed if isinstance(parsed, list) else [value]
            except Exception:
                mods = [value]
        else:
            mods = [value]
    elif raw_modules is not None:
        mods = [raw_modules]
    return [str(m or "").strip().upper() for m in mods if str(m or "").strip()]


def _parse_json_value(value: Any, default: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except Exception:
                return default
    return value if value is not None else default


def _normalize_status(raw_status: Any) -> str:
    return str(raw_status or "").strip().upper()


def _camera_identity(raw_camera: Dict[str, Any]) -> tuple[str, str]:
    camera_id = str(raw_camera.get("id") or "").strip()
    camera_code = str(raw_camera.get("code") or raw_camera.get("name") or camera_id).strip()
    return camera_id, camera_code


def _target_camera_allowed(raw_camera: Dict[str, Any]) -> bool:
    target_codes = {str(code).strip() for code in getattr(mqttConfig, "camera_codes", []) if str(code).strip()}
    target_ids = {str(camera_id).strip() for camera_id in getattr(mqttConfig, "camera_ids", []) if str(camera_id).strip()}
    if not target_codes and not target_ids:
        return True

    camera_id, camera_code = _camera_identity(raw_camera)
    return camera_code in target_codes or camera_id in target_ids


def _select_stream_url(raw_camera: Dict[str, Any]) -> Optional[str]:
    restream_urls = _parse_json_value(
        raw_camera.get("restream_urls") or raw_camera.get("restreamUrls"),
        {},
    )

    if isinstance(restream_urls, dict):
        candidates = (
            mqttConfig.ai_module,
            mqttConfig.ai_module.lower(),
            mqttConfig.ai_module.upper(),
        )
        for key in candidates:
            url = restream_urls.get(key)
            if isinstance(url, str) and url.strip():
                return url.strip()

    if isinstance(restream_urls, list):
        for item in restream_urls:
            if isinstance(item, str) and item.strip():
                return item.strip()

    fallback = (
        raw_camera.get("rtsp_url")
        or raw_camera.get("rtspUrl")
        or raw_camera.get("record_url")
        or raw_camera.get("recordUrl")
        or raw_camera.get("origin_url")
        or raw_camera.get("originUrl")
        or raw_camera.get("stream_url")
        or raw_camera.get("streamUrl")
        or raw_camera.get("rtsp")
        or raw_camera.get("url")
        or raw_camera.get("link")
    )
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip()
    return None


_PLACEHOLDER_RTSP_HOSTS = {"host.docker.internal", "localhost", "127.0.0.1"}


def _rewrite_rtsp_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host or host not in _PLACEHOLDER_RTSP_HOSTS:
        return url
    replacement = (os.getenv("DS_RTSP_HOST") or "192.168.1.250").strip()
    if not replacement or replacement.lower() == host:
        return url
    userinfo = ""
    if parsed.username:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    port = f":{parsed.port}" if parsed.port else ""
    rewritten = urlunparse(parsed._replace(netloc=f"{userinfo}{replacement}{port}"))
    print(f"RTSP_HOST_REWRITE path={parsed.path} from={host} to={replacement}")
    return rewritten


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _find_zones_for_camera(cam: CameraConfig, polygon_map: Dict[str, list]) -> list | None:
    for key in (cam.id, cam.code, cam.name):
        if key is not None and key in polygon_map:
            return polygon_map[key]
    for key in (cam.id, cam.code, cam.name):
        if key is not None and str(key).strip() in polygon_map:
            return polygon_map[str(key).strip()]
    return None


def _attach_zones(cameras: List[CameraConfig], polygon_map: Optional[Dict[str, list]]) -> None:
    if not polygon_map:
        return
    for cam in cameras:
        zones = _find_zones_for_camera(cam, polygon_map)
        if not zones:
            continue
        cam.zones = zones
        cam.polygon = zones[0]["polygon"] if zones else None
        cam.zone_id = zones[0].get("zone_id") if zones else None
        cam.zone_name = zones[0].get("zone_name") if zones else None


def _build_camera_config(
    raw_camera: Dict[str, Any],
    index: int,
    rtsp: str,
    ai_modules: List[str],
    status: str,
) -> CameraConfig:
    restream_urls = _parse_json_value(
        raw_camera.get("restream_urls") or raw_camera.get("restreamUrls"),
        {},
    )
    camera_id, camera_code = _camera_identity(raw_camera)

    cfg = CameraConfig()
    cfg.index = index
    cfg.id = camera_id or None
    cfg.name = raw_camera.get("name")
    cfg.code = camera_code or cfg.name or cfg.id
    cfg.status = status
    cfg.ai_modules = ai_modules
    cfg.restream_urls = restream_urls if isinstance(restream_urls, dict) else None
    cfg.stream_url = (
        raw_camera.get("stream_url")
        or raw_camera.get("streamUrl")
        or raw_camera.get("rtsp_url")
        or raw_camera.get("rtspUrl")
    )
    cfg.comp_id = raw_camera.get("comp_id") or raw_camera.get("compId") or raw_camera.get("company_id")
    cfg.area_id = raw_camera.get("area_id") or raw_camera.get("areaId")
    cfg.event_type_id = raw_camera.get("event_type_id") or raw_camera.get("eventTypeId")
    cfg.latitude = _as_float(raw_camera.get("latitude"))
    cfg.longitude = _as_float(raw_camera.get("longitude"))
    cfg.compName = raw_camera.get("compName") or raw_camera.get("companyCode") or cfg.comp_id or "Unknown"
    cfg.rtsp = rtsp
    return cfg


def select_cameras_from_payload(
    payload: Dict[str, Any],
    polygon_map: Optional[Dict[str, list]] = None,
) -> List[CameraConfig]:
    if not isinstance(payload, dict):
        return []

    raw_cameras = payload.get("cameras") or []
    if not isinstance(raw_cameras, list):
        return []

    selected: List[CameraConfig] = []
    for raw_camera in raw_cameras:
        if not isinstance(raw_camera, dict):
            continue

        if not _target_camera_allowed(raw_camera):
            continue

        ai_modules = _normalize_ai_modules(raw_camera.get("ai_modules") or raw_camera.get("aiModules"))
        if mqttConfig.ai_module not in ai_modules:
            continue

        status = _normalize_status(raw_camera.get("status"))
        # if status != "ONLINE":
        #     continue

        rtsp = _select_stream_url(raw_camera)
        if not rtsp:
            continue
        rtsp = _rewrite_rtsp_url(rtsp)

        cfg = _build_camera_config(
            raw_camera=raw_camera,
            index=len(selected),
            rtsp=rtsp,
            ai_modules=ai_modules,
            status=status,
        )
        selected.append(cfg)

    _attach_zones(selected, polygon_map)
    return selected


def load_cameras_from_mqtt() -> List[CameraConfig]:
    topics = build_cameras_topics()
    if not topics:
        return []

    result_event = threading.Event()
    cameras_by_topic: Dict[str, List[CameraConfig]] = {}
    state_lock = threading.Lock()
    error_holder: Dict[str, str] = {}
    expected_topics = set(topics)

    def on_connect(client: mqtt.Client, userdata, flags, rc):
        if rc != 0:
            error_holder["error"] = f"MQTT connect failed with code {rc}"
            result_event.set()
            return
        for topic in topics:
            client.subscribe(topic, qos=1)
        request_cameras_getdevice(client)

    def on_message(client: mqtt.Client, userdata, msg):
        try:
            if not msg.payload:
                selected: List[CameraConfig] = []
            else:
                payload = json.loads(msg.payload.decode("utf-8"))
                selected = select_cameras_from_payload(payload)
            with state_lock:
                cameras_by_topic[msg.topic] = selected
                if expected_topics.issubset(cameras_by_topic.keys()):
                    result_event.set()
        except Exception as e:
            error_holder["error"] = f"Error parsing camera payload: {e}"

    client = mqtt.Client(
        client_id=mqtt_client_id("ds_camera_loader"),
        clean_session=True,
    )
    client.on_connect = on_connect
    client.on_message = on_message

    if mqttConfig.username:
        client.username_pw_set(mqttConfig.username, mqttConfig.password)

    try:
        client.connect(mqttConfig.broker, mqttConfig.port, 60)
    except Exception as e:
        error_holder["error"] = f"MQTT connect error: {e}"
        return []

    client.loop_start()
    result_event.wait(timeout=15.0)
    with state_lock:
        received = set(cameras_by_topic.keys())
    if not expected_topics.issubset(received):
        time.sleep(1.5)
    client.loop_stop()
    client.disconnect()

    with state_lock:
        cameras_result = merge_camera_groups(list(cameras_by_topic.values()))
        received = set(cameras_by_topic.keys())

    if error_holder.get("error") and not cameras_result:
        return []

    if not cameras_result:
        return []

    missing = sorted(expected_topics - received)
    print(
        f"CAMERAS_LOADED zones={len(received)}/{len(expected_topics)} "
        f"count={len(cameras_result)} missing={missing}"
    )

    polygon_map = load_polygons_from_mqtt([str(c.code) for c in cameras_result if c.code])
    _attach_zones(cameras_result, polygon_map)

    return cameras_result
