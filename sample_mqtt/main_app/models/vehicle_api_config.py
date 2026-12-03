from dataclasses import dataclass
from typing import Any

import yaml


@dataclass
class VehicleAPIEndpoints:
    bcs_classify: str
    plate_recognize: str
    helmet_overload_classify: str


@dataclass
class VehicleAPIConfig:
    base_url: str
    timeout: float
    max_image_bytes: int
    jpeg_quality: int
    request_interval: float
    absent_timeout: float
    max_queue_size: int
    jpeg_queue_size: int
    jpeg_workers: int
    upload_workers: int
    api_workers: int
    event_queue_size: int
    bcs_image_size: tuple[int, int]
    endpoints: VehicleAPIEndpoints

    @classmethod
    def load(cls, path: str = "resources/configs/api.yaml") -> "VehicleAPIConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a YAML mapping")

        config = _required_mapping(data, "vehicle_api", path)
        endpoints = _required_mapping(config, "endpoints", path)

        return cls(
            base_url=str(_required(config, "base_url", path)).rstrip("/"),
            timeout=float(_required(config, "timeout", path)),
            max_image_bytes=int(_required(config, "max_image_bytes", path)),
            jpeg_quality=int(_required(config, "jpeg_quality", path)),
            request_interval=float(_required(config, "request_interval", path)),
            absent_timeout=float(_required(config, "absent_timeout", path)),
            max_queue_size=int(_required(config, "max_queue_size", path)),
            jpeg_queue_size=int(config.get("jpeg_queue_size", 32)),
            jpeg_workers=max(1, int(config.get("jpeg_workers", 2))),
            upload_workers=max(2, int(config.get("upload_workers", 8))),
            api_workers=max(1, int(config.get("api_workers", 8))),
            event_queue_size=int(config.get("event_queue_size", 128)),
            bcs_image_size=_as_size(config.get("bcs_image_size", [240, 240]), "bcs_image_size", path),
            endpoints=VehicleAPIEndpoints(
                bcs_classify=str(_required(endpoints, "bcs_classify", path)),
                plate_recognize=str(_required(endpoints, "plate_recognize", path)),
                helmet_overload_classify=str(_required(endpoints, "helmet_overload_classify", path)),
            ),
        )


def _required(mapping: dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required key '{key}' in {path}")
    value = mapping[key]
    if value is None or value == "":
        raise ValueError(f"Required key '{key}' in {path} cannot be empty")
    return value


def _required_mapping(mapping: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    value = _required(mapping, key, path)
    if not isinstance(value, dict):
        raise TypeError(f"Required key '{key}' in {path} must be a mapping")
    return value


def _as_size(value: Any, key: str, path: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise TypeError(f"Key '{key}' in {path} must be [height, width]")
    height = int(value[0])
    width = int(value[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Key '{key}' in {path} must contain positive values")
    return height, width


vehicleAPIConfig = VehicleAPIConfig.load()
