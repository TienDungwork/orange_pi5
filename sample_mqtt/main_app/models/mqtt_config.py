from dataclasses import dataclass
import os
import time
import yaml


def _normalize_filter_values(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        values = value
    else:
        values = str(value).split(",")
    return [str(v).strip() for v in values if str(v).strip()]


def _normalize_zone_ids(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (int, str)):
        values = str(value).replace(";", ",").split(",")
    elif isinstance(value, list):
        values = value
    else:
        values = [value]
    zone_ids: list[int] = []
    for item in values:
        text = str(item).strip()
        if not text:
            continue
        try:
            zone_id = int(text)
        except (TypeError, ValueError):
            continue
        if zone_id not in zone_ids:
            zone_ids.append(zone_id)
    return zone_ids


@dataclass
class MQTTConfig:
    broker: str
    port: int
    username: str
    password: str
    zone_ids: list[int]
    zone_id: int
    ai_module: str
    cameras_topic_template: str
    cameras_getdevice_topic_template: str
    polygons_topic: str
    bbox_topic_template: str
    zone_flow_events_topic: str
    storage_api_url: str
    storage_category: str
    camera_codes: list[str]
    camera_ids: list[str]
    instance_id: str

    @classmethod
    def load(cls, path: str = "resources/configs/mqtt.yaml") -> "MQTTConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}

        mqtt = data.get("mqtt", {}) or {}
        http = data.get("http", {}) or {}

        zone_ids = _normalize_zone_ids(
            os.getenv("ZONE_IDS")
            or os.getenv("ZONE_ID")
            or mqtt.get("zone_ids")
            or mqtt.get("zone_id")
            or mqtt.get("company_id")
        )

        return cls(
            broker=str(mqtt["broker"]),
            port=int(mqtt["port"]),
            username=str(mqtt.get("username", "")),
            password=str(mqtt.get("password", "")),
            zone_ids=zone_ids,
            zone_id=zone_ids[0] if zone_ids else 0,
            ai_module=str(mqtt["ai_module"]).upper(),
            cameras_topic_template=str(
                mqtt.get(
                    "cameras_topic_template",
                    "smart_vms/cameras/zone/{zone_id}",
                )
            ),
            cameras_getdevice_topic_template=str(
                mqtt.get(
                    "cameras_getdevice_topic_template",
                    "smart_vms/cameras/getdevice/zone/{zone_id}",
                )
            ),
            polygons_topic=str(
                mqtt.get(
                    "polygons_topic",
                    "smart_vms/cameras/{camera_code}/ai_zones",
                )
            ),
            bbox_topic_template=str(mqtt["bbox_topic_template"]),
            zone_flow_events_topic=str(mqtt["zone_flow_events_topic"]),
            storage_api_url=str(
                os.getenv("STORAGE_API_URL") or http.get("storage_api_url", "")
            ).rstrip("/"),
            storage_category=str(http.get("storage_category", "vehicle")),
            camera_codes=_normalize_filter_values(
                os.getenv("CAMERA_CODE")
                or os.getenv("CAMERA_CODES")
                or mqtt.get("camera_codes")
                or mqtt.get("camera_code")
            ),
            camera_ids=_normalize_filter_values(
                os.getenv("CAMERA_ID")
                or os.getenv("CAMERA_IDS")
                or mqtt.get("camera_ids")
                or mqtt.get("camera_id")
            ),
            instance_id=str(
                os.getenv("INSTANCE_ID")
                or os.getenv("CAMERA_SHARD_INDEX")
                or mqtt.get("instance_id")
                or "0"
            ).strip()
            or "0",
        )


def mqtt_client_id(prefix: str) -> str:
    return f"{prefix}_{mqttConfig.instance_id}_{os.getpid()}_{int(time.time() * 1000)}"


mqttConfig = MQTTConfig.load()
