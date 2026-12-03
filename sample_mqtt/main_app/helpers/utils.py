import cv2
import numpy as np
from typing import List, Optional


def build_polygon_contour(polygon: list, frame_shape=None):
    if not polygon or len(polygon) < 3:
        return None
    try:
        pts = np.array(polygon, dtype=np.float32)
        if pts.size == 0 or len(pts.shape) != 2 or pts.shape[1] != 2:
            return None
        if frame_shape is not None and len(frame_shape) >= 2 and float(np.max(np.abs(pts))) <= 1.5:
            frame_height = float(frame_shape[0])
            frame_width = float(frame_shape[1])
            pts[:, 0] *= frame_width
            pts[:, 1] *= frame_height
        if not pts.flags['C_CONTIGUOUS']:
            pts = np.ascontiguousarray(pts)
        return pts.reshape(-1, 1, 2)
    except (ValueError, TypeError):
        return None


def _is_point_inside_contour(contour, x, y):
    return cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0


def build_zone_contours(zones: list, frame_shape=None) -> list:
    contours = []
    for z in zones:
        poly = z["polygon"] if isinstance(z, dict) else z
        c = build_polygon_contour(poly, frame_shape=frame_shape)
        if c is not None:
            contours.append(c)
    return contours


def _is_bbox_anchor_inside_any(contours: list, bbox: list) -> bool:
    x1, y1, x2, y2 = bbox[:4]
    cx = (float(x1) + float(x2)) / 2.0
    cy = (float(y1) + float(y2)) / 2.0
    anchors = ((cx, float(y1)), (cx, float(y2)), (cx, cy))
    for contour in contours:
        for x, y in anchors:
            if _is_point_inside_contour(contour, x, y):
                return True
    return False


def filter_ids_inside_contours(tracked_dict: dict, contours: list) -> dict:
    if not contours:
        return {}
    return {
        oid: bbox
        for oid, bbox in tracked_dict.items()
        if _is_bbox_anchor_inside_any(contours, bbox)
    }


def get_ids_inside_zones(
    tracked_dict: dict,
    zones: Optional[List[dict]],
    frame_shape=None,
) -> dict:
    if not zones:
        return {}
    contours = build_zone_contours(zones, frame_shape=frame_shape)
    return filter_ids_inside_contours(tracked_dict, contours)
