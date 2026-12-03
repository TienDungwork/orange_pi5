from __future__ import annotations

import threading
import uuid
from typing import Any, Optional

import cv2
import numpy as np
import requests
from turbojpeg import TJPF_BGR, TurboJPEG

from ..models.mqtt_config import mqttConfig

_jpeg_local = threading.local()
_storage_local = threading.local()


def _turbo_jpeg() -> TurboJPEG:
    jpeg = getattr(_jpeg_local, "jpeg", None)
    if jpeg is None:
        jpeg = TurboJPEG()
        _jpeg_local.jpeg = jpeg
    return jpeg


def _storage_session() -> requests.Session:
    session = getattr(_storage_local, "session", None)
    if session is None:
        session = requests.Session()
        _storage_local.session = session
    return session


def encode_jpeg_for_api(
    image_bgr,
    *,
    max_bytes: int = 2_000_000,
    quality: int = 90,
    keep_geometry: bool = False,
):
    """Return JPEG bytes and the BGR image that was encoded.

    keep_geometry=True keeps original width/height (aspect ratio unchanged).
    File size is reduced by JPEG quality only; never resize the pixel grid.
    """
    if image_bgr is None:
        return None, None

    quality = max(40, min(int(quality), 95))
    jpeg = _turbo_jpeg()
    scales = (1.0,) if keep_geometry else (1.0, 0.85, 0.7, 0.55)
    last_content = None
    last_image = image_bgr
    for scale in scales:
        encoded_image = image_bgr
        if scale < 1.0:
            encoded_image = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for q in range(quality, 39, -10):
            try:
                content = jpeg.encode(encoded_image, quality=int(q), pixel_format=TJPF_BGR)
            except Exception:
                return None, None
            if not content:
                continue
            last_content = content
            last_image = encoded_image
            if len(content) <= max_bytes:
                return content, encoded_image
    if keep_geometry and last_content:
        return last_content, last_image
    return None, None


def encode_jpeg_under_limit(
    image_bgr,
    *,
    max_bytes: int = 2_000_000,
    quality: int = 90,
) -> Optional[bytes]:
    content, _ = encode_jpeg_for_api(
        image_bgr,
        max_bytes=max_bytes,
        quality=quality,
    )
    return content


def rgba_to_bgr(frame_rgba):
    if frame_rgba is None:
        return None
    try:
        if not isinstance(frame_rgba, np.ndarray):
            return None
        if frame_rgba.ndim != 3:
            return None
        if frame_rgba.shape[2] == 4:
            return cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
        if frame_rgba.shape[2] == 3:
            return frame_rgba.copy()
    except Exception:
        return None
    return None


def resize_bgr_to_size(image_bgr, target_hw: tuple[int, int]):
    if image_bgr is None:
        return None
    try:
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        if target_h <= 0 or target_w <= 0:
            return image_bgr
        if image_bgr.shape[:2] == (target_h, target_w):
            return image_bgr
        return cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    except Exception:
        return image_bgr


def crop_bbox(image_bgr, bbox: list):
    if image_bgr is None or not bbox or len(bbox) < 4:
        return None
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(0, min(w, int(bbox[2])))
    y2 = max(0, min(h, int(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def decode_jpeg_bgr(content: bytes):
    if not content:
        return None
    try:
        return _turbo_jpeg().decode(content, pixel_format=TJPF_BGR)
    except Exception:
        try:
            array = np.frombuffer(content, dtype=np.uint8)
            return cv2.imdecode(array, cv2.IMREAD_COLOR)
        except Exception:
            return None


def annotate_bbox(image_bgr, bbox: list, *, color=(0, 255, 0), thickness: int = 3):
    if image_bgr is None or not bbox or len(bbox) < 4:
        return None
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(0, min(w - 1, int(bbox[2])))
    y2 = max(0, min(h - 1, int(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return annotated
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(1, int(thickness)))
    return annotated


def annotate_jpeg_bbox(
    content: bytes,
    bbox: list,
    *,
    source_size: tuple[int, int] | None = None,
    quality: int = 90,
    max_bytes: int = 2_000_000,
) -> Optional[bytes]:
    if not content or not bbox or len(bbox) < 4:
        return content
    image = decode_jpeg_bgr(content)
    if image is None:
        return content
    draw = list(bbox[:4])
    if source_size:
        src_w, src_h = int(source_size[0]), int(source_size[1])
        dst_h, dst_w = image.shape[:2]
        if src_w > 0 and src_h > 0 and (src_w != dst_w or src_h != dst_h):
            sx = float(dst_w) / float(src_w)
            sy = float(dst_h) / float(src_h)
            draw = [draw[0] * sx, draw[1] * sy, draw[2] * sx, draw[3] * sy]
    annotated = annotate_bbox(image, draw)
    if annotated is None:
        return content
    encoded, _ = encode_jpeg_for_api(
        annotated,
        max_bytes=max_bytes,
        quality=quality,
        keep_geometry=True,
    )
    return encoded or content


def crop_plate_roi(vehicle_bgr):
    if vehicle_bgr is None:
        return None
    h, w = vehicle_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    x1 = int(w * 0.08)
    x2 = int(w * 0.92)
    y1 = int(h * 0.45)
    y2 = int(h * 0.95)
    if x2 <= x1 or y2 <= y1:
        return vehicle_bgr
    return vehicle_bgr[y1:y2, x1:x2].copy()


def _find_plate_result_value(plate_result: dict[str, Any], keys: tuple[str, ...]):
    for key in keys:
        value = plate_result.get(key)
        if value is not None:
            return value
    for parent_key in ("data", "result", "payload", "plate", "license_plate"):
        parent = plate_result.get(parent_key)
        if isinstance(parent, dict):
            value = _find_plate_result_value(parent, keys)
            if value is not None:
                return value
    return None


def _point_from_value(value):
    if isinstance(value, dict):
        x = value.get("x", value.get("X", value.get("left")))
        y = value.get("y", value.get("Y", value.get("top")))
        if x is None or y is None:
            return None
        try:
            return [float(x), float(y)]
        except (TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return [float(value[0]), float(value[1])]
        except (TypeError, ValueError):
            return None
    return None


def _extract_keypoints(value):
    if isinstance(value, dict):
        named_keys = (
            ("top_left", "tl", "left_top"),
            ("top_right", "tr", "right_top"),
            ("bottom_right", "br", "right_bottom"),
            ("bottom_left", "bl", "left_bottom"),
        )
        named_points = []
        for aliases in named_keys:
            point = None
            for key in aliases:
                if key in value:
                    point = _point_from_value(value.get(key))
                    break
            if point is not None:
                named_points.append(point)
        if len(named_points) >= 4:
            return named_points[:4]
        if "points" in value:
            return _extract_keypoints(value.get("points"))
        if "keypoints" in value:
            return _extract_keypoints(value.get("keypoints"))
        points = [_point_from_value(item) for item in value.values()]
        points = [point for point in points if point is not None]
        return points[:4] if len(points) >= 4 else None

    if not isinstance(value, (list, tuple)):
        return None

    if len(value) >= 8 and all(not isinstance(item, (list, tuple, dict)) for item in value[:8]):
        try:
            return [[float(value[index]), float(value[index + 1])] for index in range(0, 8, 2)]
        except (TypeError, ValueError):
            return None

    points = [_point_from_value(item) for item in value]
    points = [point for point in points if point is not None]
    return points[:4] if len(points) >= 4 else None


def _normalize_points(points, image_shape):
    h, w = image_shape[:2]
    if h <= 0 or w <= 0:
        return None
    pts = np.asarray(points, dtype="float32")
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return None
    if float(np.max(pts[:, 0])) <= 1.5 and float(np.max(pts[:, 1])) <= 1.5:
        pts[:, 0] *= w
        pts[:, 1] *= h
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts


def _order_quad_points(points):
    rect = np.zeros((4, 2), dtype="float32")
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)
    rect[0] = points[np.argmin(total)]
    rect[2] = points[np.argmax(total)]
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    if len({tuple(point) for point in rect.tolist()}) < 4:
        return None
    return rect


def _warp_plate_from_keypoints(image_bgr, keypoints):
    points = _normalize_points(keypoints, image_bgr.shape)
    if points is None:
        return None
    rect = _order_quad_points(points)
    if rect is None:
        return None

    tl, tr, br, bl = rect
    width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    target_w = int(round(width))
    target_h = int(round(height))
    if target_w < 4 or target_h < 4:
        return None

    target = np.array(
        [
            [0, 0],
            [target_w - 1, 0],
            [target_w - 1, target_h - 1],
            [0, target_h - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, target)
    return cv2.warpPerspective(image_bgr, matrix, (target_w, target_h))


def _normalize_bbox(bbox, image_shape):
    if image_shape is None or len(image_shape) < 2:
        return None
    h, w = image_shape[:2]
    if h <= 0 or w <= 0:
        return None
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox[:4]]
    except (TypeError, ValueError):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1 *= w
        x2 *= w
        y1 *= h
        y2 *= h
    x1 = max(0.0, min(w - 1.0, x1))
    y1 = max(0.0, min(h - 1.0, y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _parse_plate_bbox(plate_result: dict[str, Any]):
    bbox = _find_plate_result_value(plate_result, ("plate_bbox", "bbox"))
    if isinstance(bbox, dict):
        x1 = bbox.get("x1", bbox.get("left"))
        y1 = bbox.get("y1", bbox.get("top"))
        x2 = bbox.get("x2")
        y2 = bbox.get("y2")
        if x2 is None and bbox.get("width") is not None and x1 is not None:
            x2 = float(x1) + float(bbox.get("width"))
        if y2 is None and bbox.get("height") is not None and y1 is not None:
            y2 = float(y1) + float(bbox.get("height"))
        bbox = [x1, y1, x2, y2]
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return list(bbox[:4])
    return None


def _resolve_plate_geometry(plate_result: Optional[dict], image_shape):
    if not isinstance(plate_result, dict):
        return None, None
    keypoints = _find_plate_result_value(
        plate_result,
        ("keypoints", "plate_keypoints", "points", "plate_points", "corners", "quad"),
    )
    keypoints = _extract_keypoints(keypoints)
    if keypoints:
        return "keypoints", keypoints
    bbox = _parse_plate_bbox(plate_result)
    if bbox is not None:
        return "bbox", bbox
    return None, None


def warp_plate_from_result(image_bgr, plate_result: Optional[dict]):
    if image_bgr is None or not isinstance(plate_result, dict):
        return None
    kind, geometry = _resolve_plate_geometry(plate_result, image_bgr.shape)
    if kind != "keypoints":
        return None
    return _warp_plate_from_keypoints(image_bgr, geometry)


def crop_plate_from_result(image_bgr, plate_result: Optional[dict]):
    if image_bgr is None or not isinstance(plate_result, dict):
        return None
    warped = warp_plate_from_result(image_bgr, plate_result)
    if warped is not None:
        return warped
    kind, geometry = _resolve_plate_geometry(plate_result, image_bgr.shape)
    if kind == "bbox":
        local_bbox = _normalize_bbox(geometry, image_bgr.shape)
        if local_bbox is not None:
            return crop_bbox(image_bgr, local_bbox)
    return None


def upscale_plate_crop(plate_crop, target_bgr):
    """Upscale plate crop from API-space image to original vehicle crop when possible."""
    if plate_crop is None or target_bgr is None:
        return plate_crop
    target_h, target_w = target_bgr.shape[:2]
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h <= 0 or crop_w <= 0:
        return plate_crop
    if crop_h >= target_h or crop_w >= target_w:
        return plate_crop
    scale = min(target_w / crop_w, target_h / crop_h, 4.0)
    if scale <= 1.05:
        return plate_crop
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    return cv2.resize(plate_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def upload_jpeg_to_storage(content: bytes, camera_code: str) -> Optional[str]:
    """Upload JPEG via storage HTTP API; return only its object key."""
    storage_api_url = (mqttConfig.storage_api_url or "").strip()
    storage_category = (mqttConfig.storage_category or "vehicle").strip()
    if not storage_api_url or not content or not camera_code:
        return None
    try:
        filename = f"{uuid.uuid4().hex}.jpg"
        resp = _storage_session().post(
            f"{storage_api_url.rstrip('/')}/upload/file",
            data={
                "camera_id": str(camera_code),
                "category": storage_category,
            },
            files={
                "file": (filename, content, "image/jpeg"),
            },
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("success") is False:
            return None

        object_key = data.get("object_key")
        return str(object_key) if object_key else None
    except Exception:
        return None
