from __future__ import annotations

import threading
from typing import Any, Optional

import requests

from ..helpers.log import tlog
from ..models.vehicle_api_config import vehicleAPIConfig
from .image_payloads import encode_jpeg_for_api, encode_jpeg_under_limit


class VehicleAPIClient:
    def __init__(self):
        self.base_url = vehicleAPIConfig.base_url.rstrip("/")
        self.timeout = vehicleAPIConfig.timeout
        self.max_image_bytes = vehicleAPIConfig.max_image_bytes
        self.jpeg_quality = vehicleAPIConfig.jpeg_quality
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def classify_bcs(self, camera_id: str, object_id: str, image_bgr) -> Optional[dict[str, Any]]:
        return self._post_jpeg(
            vehicleAPIConfig.endpoints.bcs_classify,
            camera_id=camera_id,
            object_id=object_id,
            image_bgr=image_bgr,
            keep_geometry=False,
        )

    def recognize_plate(self, camera_id: str, object_id: str, image_bgr) -> Optional[dict[str, Any]]:
        return self._post_jpeg(
            vehicleAPIConfig.endpoints.plate_recognize,
            camera_id=camera_id,
            object_id=object_id,
            image_bgr=image_bgr,
            keep_geometry=True,
        )

    def recognize_plate_jpeg(self, camera_id: str, object_id: str, content: bytes) -> Optional[dict[str, Any]]:
        return self._post_jpeg_bytes(
            vehicleAPIConfig.endpoints.plate_recognize,
            camera_id=camera_id,
            object_id=object_id,
            content=content,
        )

    def classify_helmet_overload(self, camera_id: str, object_id: str, image_bgr) -> Optional[dict[str, Any]]:
        return self._post_jpeg(
            vehicleAPIConfig.endpoints.helmet_overload_classify,
            camera_id=camera_id,
            object_id=object_id,
            image_bgr=image_bgr,
            keep_geometry=True,
        )

    def _post_jpeg(
        self,
        endpoint: str,
        *,
        camera_id: str,
        object_id: str,
        image_bgr,
        keep_geometry: bool = False,
    ) -> Optional[dict[str, Any]]:
        content, _ = encode_jpeg_for_api(
            image_bgr,
            max_bytes=self.max_image_bytes,
            quality=self.jpeg_quality,
            keep_geometry=keep_geometry,
        )
        if not content:
            tlog("zone_flow", f"Vehicle API skip {endpoint}: jpeg-failed camera={camera_id} object={object_id}")
            return None
        return self._post_jpeg_bytes(
            endpoint,
            camera_id=camera_id,
            object_id=object_id,
            content=content,
        )

    def _post_jpeg_bytes(
        self,
        endpoint: str,
        *,
        camera_id: str,
        object_id: str,
        content: bytes,
    ) -> Optional[dict[str, Any]]:
        if not content:
            return None

        try:
            resp = self._session().post(
                f"{self.base_url}{endpoint}",
                data={
                    "camera_id": str(camera_id),
                    "object_id": str(object_id),
                },
                files={
                    "image": ("image.jpg", content, "image/jpeg"),
                },
                timeout=self.timeout,
            )
            status = resp.status_code
            resp.raise_for_status()
            parsed = resp.json() if resp.content else {}
            if isinstance(parsed, dict):
                tlog("zone_flow", f"Vehicle API {endpoint} status={status} camera={camera_id} object={object_id}")
                return parsed
            tlog("zone_flow", f"Vehicle API {endpoint} status={status} non-dict camera={camera_id} object={object_id}")
            return {}
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            tlog("zone_flow", f"Vehicle API {endpoint} http={status} camera={camera_id} object={object_id}")
            return None
        except ValueError as e:
            tlog("zone_flow", f"Vehicle API {endpoint} invalid-json={e} camera={camera_id} object={object_id}")
            return None
        except requests.RequestException as e:
            tlog("zone_flow", f"Vehicle API {endpoint} error={e} camera={camera_id} object={object_id}")
            return None
