from __future__ import annotations

import concurrent.futures
import queue
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2

from ..helpers.log import tlog
from ..models.camera_config import CameraConfig
from ..models.mqtt_config import mqttConfig
from ..models.param_config import paramConfig
from ..models.vehicle_api_config import vehicleAPIConfig
from ..models.violation_config import violationConfig
from .image_payloads import (
    annotate_bbox,
    annotate_jpeg_bbox,
    crop_plate_from_result,
    encode_jpeg_for_api,
    encode_jpeg_under_limit,
    resize_bgr_to_size,
    rgba_to_bgr,
    upscale_plate_crop,
    upload_jpeg_to_storage,
    warp_plate_from_result,
)
from .vehicle_api_client import VehicleAPIClient
from .vehicle_event_publisher import VehicleEventPublisher


_VIOLATION_CROP_IMAGES_DIR = Path("crop_images") / "violation"
_WARPED_PLATE_DIR = Path("data")


@dataclass(slots=True)
class VehicleAPIJob:
    key: tuple[str, str]
    camera_id: str
    camera_code: str
    camera_name: str
    object_id: str
    class_id: int
    vehicle_type: str
    bbox: list
    timestamp: float
    draw_bbox: list | None = None
    crop_bbox: list | None = None
    needs_plate: bool = True
    needs_full_frame: bool = False
    source_id: int = -1
    frame_num: int = -1
    snapshot_key: tuple[int, int] | None = None
    crop_rgba: object = None
    full_frame_rgba: object = None
    crop_bgr: object = None
    snapshot_jpeg: Optional[bytes] = None
    # Exit capture. May displace a queued in-zone plate retry when the queue is full.
    priority: bool = False


@dataclass(slots=True)
class VehicleFinalizeJob:
    key: tuple[str, str]
    force: bool = False


@dataclass
class VehicleCandidateState:
    camera_name: str
    object_id: str
    first_seen: float
    last_seen: float
    event_seen: bool = False


@dataclass
class VehicleTrackState:
    camera_id: str
    camera_code: str
    camera_name: str
    object_id: str
    class_id: int
    vehicle_type: str
    first_seen: float
    last_seen: float
    last_bbox: Optional[list] = None
    direction_enabled: bool = False
    entry_direction: Optional[str] = None
    last_direction: Optional[str] = None
    plate_attempts: int = 0
    last_request_at: float = 0.0
    # True only for the tracker frame selected for RGBA capture.
    capture_due: bool = False
    in_flight: bool = False
    finalize_queued: bool = False
    left_zone: bool = False
    event_sent: bool = False
    publishing: bool = False
    publish_retry_scheduled: bool = False
    publish_attempts: int = 0
    bcs: Optional[dict[str, Any]] = None
    plate: Optional[dict[str, Any]] = None
    helmet_overload: Optional[dict[str, Any]] = None
    event_frame_at: Optional[float] = None
    full_frame_jpeg: Optional[bytes] = None
    crop_jpeg: Optional[bytes] = None
    snapshot_base64: Optional[str] = None
    snapshot_url: Optional[str] = None
    # One extra full-frame capture after the vehicle leaves without evidence.
    # A dropped exit capture may be retried once, after plate_request_interval.
    exit_capture_sent: bool = False
    exit_capture_attempts: int = 0


@dataclass
class NoPlateRegion:
    camera_code: str
    bbox: list
    last_seen: float


def _payload(result: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not isinstance(result, dict):
        return None
    for key in ("data", "result", "payload"):
        data = result.get(key)
        if isinstance(data, dict):
            return data
    return result


def _confidence(result: Optional[dict[str, Any]], keys: tuple[str, ...]) -> float:
    if not result:
        return 0.0
    values = []
    for key in keys:
        try:
            if result.get(key) is not None:
                values.append(float(result.get(key)))
        except (TypeError, ValueError):
            pass
    return max(values) if values else 0.0


def _first_value(mapping: dict[str, Any], *keys: str):
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def _plate_text_from_result(plate: Optional[dict[str, Any]]) -> Optional[str]:
    if not isinstance(plate, dict):
        return None
    value = _first_value(plate, "plate_text", "text", "plate", "license_plate")
    text = str(value or "").strip()
    return text or None


def _is_valid_plate_text(value) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    normalized = text.upper()
    if normalized in {"UNKNOWN", "UNKOWN", "UNK", "NONE", "NULL"}:
        return False
    return not (
        normalized.endswith("_UNK")
        or normalized.endswith("-UNK")
        or normalized.endswith(" UNK")
        or normalized.endswith(".UNK")
    )


def _upper_or_none(value):
    if value is None:
        return None
    text = str(value).strip()
    return text.upper() if text else None


def _label(value) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _vehicle_type_spec(value: str) -> str:
    normalized = (value or "").strip().lower()
    mapping = {
        "car": "CAR",
        "motorcycle": "MOTORCYCLE",
        "motorbike": "MOTORCYCLE",
        "motobike": "MOTORCYCLE",
        "bike": "MOTORCYCLE",
        "truck": "TRUCK",
        "ô tô": "CAR",
        "o to": "CAR",
        "oto": "CAR",
        "xe máy": "MOTORCYCLE",
        "xe may": "MOTORCYCLE",
        "xe tải": "TRUCK",
        "xe tai": "TRUCK",
    }
    return mapping.get(normalized, normalized.upper() if normalized else "CAR")


def _car_type_from_bcs(bcs: dict[str, Any]) -> Optional[str]:
    return _upper_or_none(
        _first_value(bcs, "car_type", "vehicle_class", "body_type", "type")
    )


def _event_time_iso(ts: float) -> str:
    try:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        dt = datetime.now(timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_seat_count(value) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    match = re.search(r"\d+", str(value))
    return int(match.group(0)) if match else None


def _is_motorcycle_label(value: str) -> bool:
    normalized = (value or "").strip().lower()
    return normalized in {"motorcycle", "xe máy", "xe may", "motorbike", "motobike", "bike"}


def _is_car_label(value: str) -> bool:
    normalized = (value or "").strip().lower()
    return normalized in {"car", "ô tô", "o to", "oto", "automobile"}


def _safe_filename_part(value) -> str:
    text = str(value or "").strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._") or "unknown"


def _camera_display_name(camera: CameraConfig) -> str:
    return str(camera.name or camera.code or camera.id or camera.index or "unknown")


def _print_event_status(status: str, camera_name: str, object_id: str, reason: str = "") -> None:
    message = f"VEHICLE_EVENT {status} camera={camera_name or 'unknown'} object={object_id or 'unknown'}"
    if reason:
        message = f"{message} reason={reason}"
    print(message)


def _bbox_iou(first: list, second: list) -> float:
    if len(first) < 4 or len(second) < 4:
        return 0.0
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _direction_line_for_camera(camera: CameraConfig) -> Optional[dict]:
    for zone in camera.zones or []:
        if not isinstance(zone, dict):
            continue
        lines = zone.get("direction_lines")
        if isinstance(lines, list):
            for line in lines:
                if isinstance(line, dict):
                    return line
    return None


def _direction_for_bbox(
    camera: CameraConfig,
    bbox: list,
    frame_shape,
) -> Optional[str]:
    line = _direction_line_for_camera(camera)
    if line is None or not bbox or len(bbox) < 4:
        return None
    points = line.get("line_points")
    vector = line.get("direction_vector")
    if (
        not isinstance(points, list)
        or len(points) != 2
        or not isinstance(vector, (list, tuple))
        or len(vector) < 2
    ):
        return None
    try:
        p1x, p1y = float(points[0][0]), float(points[0][1])
        p2x, p2y = float(points[1][0]), float(points[1][1])
        vx, vy = float(vector[0]), float(vector[1])
        x = (float(bbox[0]) + float(bbox[2])) / 2.0
        y = float(bbox[1])
    except (TypeError, ValueError, IndexError):
        return None

    line_is_normalized = max(abs(p1x), abs(p1y), abs(p2x), abs(p2y)) <= 1.5
    if line_is_normalized:
        if not frame_shape or len(frame_shape) < 2:
            return None
        frame_height = float(frame_shape[0])
        frame_width = float(frame_shape[1])
        if frame_width <= 0 or frame_height <= 0:
            return None
        x /= frame_width
        y /= frame_height

    midpoint_x = (p1x + p2x) / 2.0
    midpoint_y = (p1y + p2y) / 2.0
    projection = (x - midpoint_x) * vx + (y - midpoint_y) * vy
    return "IN" if projection >= 0.0 else "OUT"


def _upload_jpeg_with_retries(content: Optional[bytes], camera_key: str, attempts: int = 3) -> Optional[str]:
    if not content:
        return None
    for attempt in range(max(1, attempts)):
        uploaded = upload_jpeg_to_storage(content, camera_key)
        if uploaded:
            return uploaded
        if attempt + 1 < attempts:
            time.sleep(0.2)
    return None


def _helmet_overload_confidence(result: Optional[dict[str, Any]]) -> float:
    return _confidence(result, ("helmet_confidence", "overload_confidence", "confidence"))


def _is_no_helmet(result: Optional[dict[str, Any]]) -> bool:
    if not result:
        return False
    return _label(_first_value(result, "helmet", "helmet_label")) in {
        "no",
        "none_helmet",
        "no_helmet",
        "without_helmet",
    }


def _is_overload(result: Optional[dict[str, Any]]) -> bool:
    if not result:
        return False
    return _label(_first_value(result, "overload", "overload_label")) in {
        "yes",
        "overload",
        "overloaded",
        "overload_passenger",
    }


def _save_warped_plate(image_bgr, job: VehicleAPIJob, plate_text: Optional[str]) -> None:
    if image_bgr is None or not _is_valid_plate_text(plate_text):
        return
    try:
        _WARPED_PLATE_DIR.mkdir(parents=True, exist_ok=True)
        timestamp_ms = int(float(job.timestamp or time.time()) * 1000)
        filename = (
            f"{timestamp_ms}_"
            f"{_safe_filename_part(job.camera_code)}_"
            f"{_safe_filename_part(job.object_id)}_"
            f"{_safe_filename_part(plate_text)}.jpg"
        )
        path = _WARPED_PLATE_DIR / filename
        if not cv2.imwrite(str(path), image_bgr):
            tlog("zone_flow", f"Failed to save warped plate path={path}")
    except Exception as e:
        tlog("zone_flow", f"Failed to save warped plate error={e}")


def _save_classified_crop(image_bgr, job: VehicleAPIJob, task: str, class_name: str) -> None:
    # Local folder saving is disabled.
    return
    if image_bgr is None or not task or not class_name:
        return
    try:
        task_part = _safe_filename_part(task)
        class_part = _safe_filename_part(class_name)
        output_dir = _VIOLATION_CROP_IMAGES_DIR / task_part / class_part
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp_ms = int(float(job.timestamp or time.time()) * 1000)
        filename = (
            f"{timestamp_ms}_"
            f"{_safe_filename_part(job.camera_code)}_"
            f"{_safe_filename_part(job.object_id)}_"
            f"{task_part}_{class_part}.jpg"
        )
        if not cv2.imwrite(str(output_dir / filename), image_bgr):
            tlog("zone_flow", f"Failed to save classified crop path={output_dir / filename}")
    except Exception as e:
        tlog("zone_flow", f"Failed to save classified crop task={task} class={class_name} error={e}")


def _save_helmet_overload_crops(image_bgr, job: VehicleAPIJob, result: Optional[dict[str, Any]]) -> None:
    if image_bgr is None or not result:
        return
    helmet_class = _first_value(result, "helmet", "helmet_label")
    overload_class = _first_value(result, "overload", "overload_label")
    if helmet_class:
        _save_classified_crop(image_bgr, job, "helmet", str(helmet_class))
    if overload_class:
        _save_classified_crop(image_bgr, job, "overload", str(overload_class))


class VehicleEventProcessor:
    def __init__(self):
        # Bounded: a saturated pipeline must never grow the process forever.
        # A dropped API job releases in_flight and refunds its plate attempt.
        self._queue: queue.Queue[object] = queue.Queue(
            maxsize=max(16, int(vehicleAPIConfig.event_queue_size))
        )
        self._dropped_jobs = 0
        self._states: dict[tuple[str, str], VehicleTrackState] = {}
        self._candidates: dict[tuple[str, str], VehicleCandidateState] = {}
        self._sent_keys: dict[tuple[str, str], float] = {}
        self._sent_key_ttl = max(300.0, float(vehicleAPIConfig.absent_timeout) * 10.0)
        self._sent_plates: dict[tuple[str, str], float] = {}
        self._publishing_plates: set[tuple[str, str]] = set()
        self._plate_dedupe_ttl = max(0.0, float(paramConfig.event.plate_dedupe_seconds))
        # 0 means keep trying while the track remains in the polygon.
        self._max_plate_attempts = max(0, int(paramConfig.event.max_plate_attempts))
        self._plate_request_interval = max(0.0, float(paramConfig.event.plate_request_interval))
        self._no_plate_dedupe_ttl = max(0.0, float(paramConfig.event.no_plate_dedupe_seconds))
        self._no_plate_regions: list[NoPlateRegion] = []
        # One JPEG per state. Cap the table so a tracker-id storm cannot
        # retain an unbounded set of images.
        self._max_states = 300
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._max_workers = max(1, int(vehicleAPIConfig.api_workers))
        self._submit_slots = threading.BoundedSemaphore(self._max_workers * 2)
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._api_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._upload_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._client = VehicleAPIClient()
        self._publisher = VehicleEventPublisher(max_queue_size=vehicleAPIConfig.max_queue_size)
        self._labels = self._load_labels()
        self.snapshot_cache = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="vehicle-event-worker",
        )
        self._api_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers * 2,
            thread_name_prefix="vehicle-event-http",
        )
        # Evidence uploads run either side by side (snapshot + plate crop) or at
        # the same time for different tracks. Upload latency (~340ms p50 on the
        # site storage) dominates the publish stage, so it must not be serial.
        self._upload_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(2, int(vehicleAPIConfig.upload_workers)),
            thread_name_prefix="vehicle-event-upload",
        )
        self._publisher.start()
        if not self._recognize_enabled():
            print("RECOGNIZE off: bbox and event image only, plate/color/helmet API skipped")
        self._thread = threading.Thread(
            target=self._run,
            name="vehicle-event-processor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self.flush()
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(timeout, 0.1))
        self._thread = None
        executor = self._executor
        api_executor = self._api_executor
        upload_executor = self._upload_executor
        self._executor = None
        self._api_executor = None
        self._upload_executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        if api_executor is not None:
            api_executor.shutdown(wait=True)
        if upload_executor is not None:
            upload_executor.shutdown(wait=True)
        self._publisher.stop(timeout=timeout)

    def flush(self) -> None:
        with self._lock:
            keys = list(self._states.keys())
            for key in keys:
                state = self._states.get(key)
                if state is not None:
                    state.finalize_queued = True
                    self._enqueue(VehicleFinalizeJob(key=key, force=True))
            for key, candidate in list(self._candidates.items()):
                if not candidate.event_seen and key not in self._states:
                    _print_event_status(
                        "missed",
                        candidate.camera_name,
                        candidate.object_id,
                        "event_branch_not_processed",
                    )
                self._candidates.pop(key, None)

    def note_tracker_frame(
        self,
        camera: CameraConfig,
        zone_dict: dict[int, list],
        all_tracked_dict: dict[int, list] | None = None,
        frame_shape=None,
    ) -> bool:
        """Update zone state without blocking the bbox thread.

        If event work still holds the lock, this frame is skipped. A later frame
        can capture the image, so bbox realtime does not wait on events.
        """
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self.observe_tracker_candidates(camera, zone_dict)
            return self.update_zone_and_reserve_capture(
                camera,
                zone_dict,
                all_tracked_dict=all_tracked_dict,
                frame_shape=frame_shape,
            )
        finally:
            self._lock.release()

    def observe_tracker_candidates(self, camera: CameraConfig, tracked_dict: dict[int, list]) -> None:
        if not camera or not camera.code:
            return

        now = time.time()
        camera_code = str(camera.code)
        camera_name = _camera_display_name(camera)
        seen_keys: set[tuple[str, str]] = set()

        with self._lock:
            for object_id, bbox in (tracked_dict or {}).items():
                if not bbox or len(bbox) < 6:
                    continue
                object_id_str = str(object_id)
                key = (camera_code, object_id_str)
                seen_keys.add(key)
                candidate = self._candidates.get(key)
                if candidate is None:
                    self._candidates[key] = VehicleCandidateState(
                        camera_name=camera_name,
                        object_id=object_id_str,
                        first_seen=now,
                        last_seen=now,
                    )
                else:
                    candidate.camera_name = camera_name
                    candidate.last_seen = now

            for key, candidate in list(self._candidates.items()):
                if key[0] != camera_code:
                    continue
                if key in seen_keys:
                    continue
                if now - candidate.last_seen < vehicleAPIConfig.absent_timeout:
                    continue
                if not candidate.event_seen and key not in self._states:
                    _print_event_status(
                        "missed",
                        candidate.camera_name,
                        candidate.object_id,
                        "event_branch_not_processed",
                    )
                self._candidates.pop(key, None)

    def update_zone_and_reserve_capture(
        self,
        camera: CameraConfig,
        tracked_dict: dict[int, list],
        all_tracked_dict: dict[int, list] | None = None,
        frame_shape=None,
    ) -> bool:
        """Refresh in-zone state and reserve at most one capture per interval."""
        reserved = [False]
        self.prepare_frame_jobs(
            camera,
            tracked_dict,
            all_tracked_dict=all_tracked_dict,
            frame_shape=frame_shape,
            reserve_only=True,
            reserved_flag=reserved,
        )
        return reserved[0]

    def prepare_frame_jobs(
        self,
        camera: CameraConfig,
        tracked_dict: dict[int, list],
        detector_dict: dict[int, list] | None = None,
        all_tracked_dict: dict[int, list] | None = None,
        frame_shape=None,
        reserve_only: bool = False,
        reserved_flag: list | None = None,
    ) -> list[VehicleAPIJob]:
        if not camera or not camera.code:
            return []
        if self._thread is None or not self._thread.is_alive():
            self.start()

        now = time.time()
        seen_keys: set[tuple[str, str]] = set()
        jobs: list[VehicleAPIJob] = []
        all_tracked_by_id = {
            str(object_id): bbox
            for object_id, bbox in (all_tracked_dict or tracked_dict or {}).items()
        }
        direction_enabled = _direction_line_for_camera(camera) is not None

        with self._lock:
            for sent_key, sent_at in list(self._sent_keys.items()):
                if now - sent_at >= self._sent_key_ttl:
                    self._sent_keys.pop(sent_key, None)
            for plate_key, sent_at in list(self._sent_plates.items()):
                if now - sent_at >= self._plate_dedupe_ttl:
                    self._sent_plates.pop(plate_key, None)
            self._no_plate_regions = [
                region
                for region in self._no_plate_regions
                if now - region.last_seen < self._no_plate_dedupe_ttl
            ]

            for object_id, bbox in (tracked_dict or {}).items():
                if not bbox or len(bbox) < 6:
                    continue
                object_id_str = str(object_id)
                camera_code = str(camera.code)
                camera_id = str(camera.id or camera.code)
                camera_name = _camera_display_name(camera)
                class_id = int(bbox[5])
                vehicle_type = self._labels.get(class_id, str(class_id))
                key = (camera_code, object_id_str)
                seen_keys.add(key)
                direction = _direction_for_bbox(camera, bbox, frame_shape)
                if self._touch_no_plate_region(camera_code, bbox, now):
                    self._sent_keys[key] = now
                    self._states.pop(key, None)
                    continue
                sent_at = self._sent_keys.get(key)
                if sent_at is not None and now - sent_at < self._sent_key_ttl:
                    continue
                candidate = self._candidates.get(key)
                if candidate is not None and not reserve_only:
                    candidate.event_seen = True

                state = self._states.get(key)
                if state is None:
                    state = VehicleTrackState(
                        camera_id=camera_id,
                        camera_code=camera_code,
                        camera_name=camera_name,
                        object_id=object_id_str,
                        class_id=class_id,
                        vehicle_type=vehicle_type,
                        first_seen=now,
                        last_seen=now,
                        last_bbox=list(bbox[:4]),
                        direction_enabled=direction_enabled,
                        entry_direction=direction,
                        last_direction=direction,
                    )
                    self._states[key] = state
                    self._cap_states_locked()
                else:
                    state.last_seen = now
                    state.last_bbox = list(bbox[:4])
                    state.class_id = class_id
                    state.vehicle_type = vehicle_type
                    state.finalize_queued = False
                    state.left_zone = False
                    state.direction_enabled = state.direction_enabled or direction_enabled
                    if state.entry_direction is None:
                        state.entry_direction = direction
                    if direction is not None:
                        state.last_direction = direction

                if not self._recognize_enabled() and state.full_frame_jpeg:
                    continue
                needs_plate = (
                    self._recognize_enabled()
                    and not self._has_complete_plate_candidate(state)
                )
                attempts_available = (
                    not needs_plate
                    or self._max_plate_attempts == 0
                    or state.plate_attempts < self._max_plate_attempts
                )
                request_interval = (
                    self._plate_request_interval
                    if needs_plate
                    else vehicleAPIConfig.request_interval
                )
                if state.capture_due and not state.in_flight:
                    # A reserved capture did not become an API job. Retry on
                    # the current frame.
                    state.capture_due = False
                    state.last_request_at = 0.0
                due = now - state.last_request_at >= request_interval
                can_request = (
                    attempts_available
                    and not state.in_flight
                    and not state.publishing
                    and not state.event_sent
                )
                if reserve_only:
                    if can_request and due and not state.capture_due:
                        state.capture_due = True
                        state.last_request_at = now
                        if reserved_flag is not None:
                            reserved_flag[0] = True
                    continue
                should_request = can_request and (state.capture_due or due)
                if should_request:
                    state.capture_due = False
                    state.last_request_at = now
                    state.in_flight = True
                    detector_bbox = (detector_dict or {}).get(object_id)
                    if needs_plate:
                        state.plate_attempts += 1
                    jobs.append(
                        VehicleAPIJob(
                            key=key,
                            camera_id=camera_id,
                            camera_code=camera_code,
                            camera_name=camera_name,
                            object_id=object_id_str,
                            class_id=class_id,
                            vehicle_type=vehicle_type,
                            bbox=list(bbox[:6]),
                            draw_bbox=list(detector_bbox[:6]) if detector_bbox else None,
                            timestamp=now,
                            needs_plate=needs_plate,
                            # Full frame is evidence only. Attempt 1 already
                            # stores a fallback frame, so middle attempts only
                            # need the crop for the plate API.
                            needs_full_frame=self._needs_full_frame(needs_plate, state),
                        )
                    )

            for key, state in list(self._states.items()):
                if key[0] != str(camera.code):
                    continue
                if key in seen_keys:
                    continue
                outside_bbox = all_tracked_by_id.get(state.object_id)
                if outside_bbox:
                    direction = _direction_for_bbox(camera, outside_bbox, frame_shape)
                    if direction is not None:
                        state.last_direction = direction
                if now - state.last_seen < vehicleAPIConfig.absent_timeout:
                    continue
                if self._has_complete_plate_candidate(state):
                    state.left_zone = True
                    if state.in_flight:
                        continue
                    self._enqueue_finalize_locked(state, key)
                    continue
                if state.in_flight:
                    # Let the last frame captured inside the zone finish. It may
                    # still produce the complete plate candidate for this vehicle.
                    state.left_zone = True
                    continue
                if self._send_all_events() and state.full_frame_jpeg:
                    state.left_zone = True
                    self._enqueue_finalize_locked(state, key)
                    continue
                if self._hold_exit_for_evidence(state, jobs, now):
                    continue
                _print_event_status("skipped", state.camera_name, state.object_id, "left_zone_no_plate")
                self._states.pop(key, None)

        return jobs

    def submit_jobs(self, jobs: list[VehicleAPIJob]) -> None:
        for job in jobs:
            self._enqueue(job)

    def _enqueue_finalize_locked(self, state: VehicleTrackState, key: tuple[str, str]) -> None:
        if state.finalize_queued or state.event_sent:
            return
        state.finalize_queued = True
        if not self._enqueue(VehicleFinalizeJob(key=key, force=True)):
            state.finalize_queued = False

    def _hold_exit_for_evidence(self, state: VehicleTrackState, jobs: list[VehicleAPIJob], now: float) -> bool:
        """Keep a vehicle that left without an image for one more capture.

        The extra capture waits out plate_request_interval, then preempts an
        in-zone plate retry if the queue is full. A second miss still drops it.
        """
        if not self._send_all_events() or state.event_sent:
            return False
        state.left_zone = True
        if state.exit_capture_sent:
            return False
        if state.last_request_at > 0 and now - state.last_request_at < self._plate_request_interval:
            return True
        needs_plate = (
            self._recognize_enabled()
            and not self._has_complete_plate_candidate(state)
            and (self._max_plate_attempts == 0 or state.plate_attempts < self._max_plate_attempts)
        )
        if needs_plate:
            state.plate_attempts += 1
        state.in_flight = True
        state.last_request_at = now
        state.exit_capture_attempts += 1
        state.exit_capture_sent = True
        bbox = list(state.last_bbox or [0.0, 0.0, 1.0, 1.0])
        while len(bbox) < 4:
            bbox.append(0.0)
        bbox = bbox[:4] + [0.0, int(state.class_id)]
        jobs.append(
            VehicleAPIJob(
                key=(state.camera_code, state.object_id),
                camera_id=state.camera_id,
                camera_code=state.camera_code,
                camera_name=state.camera_name,
                object_id=state.object_id,
                class_id=int(state.class_id),
                vehicle_type=state.vehicle_type,
                bbox=bbox,
                timestamp=now,
                needs_plate=needs_plate,
                needs_full_frame=True,
                priority=True,
            )
        )
        return True

    def _enqueue(self, job: object) -> bool:
        if self._stop_event.is_set():
            self._mark_job_dropped(job, "processor_stopped")
            return False
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            if self._is_exit_job(job) and self._evict_plate_retry():
                try:
                    self._queue.put_nowait(job)
                    return True
                except queue.Full:
                    pass
            self._dropped_jobs += 1
            self._mark_job_dropped(job, "queue_full")
            return False
        return True

    @staticmethod
    def _is_exit_job(job: object) -> bool:
        return isinstance(job, VehicleFinalizeJob) or (
            isinstance(job, VehicleAPIJob) and job.priority
        )

    def _evict_plate_retry(self) -> bool:
        """Drop one queued in-zone plate read so an exit job can enter."""
        held: list[object] = []
        evicted: VehicleAPIJob | None = None
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            self._queue.task_done()
            if evicted is None and isinstance(item, VehicleAPIJob) and not item.priority:
                evicted = item
                continue
            held.append(item)
        for item in held:
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self._dropped_jobs += 1
                self._mark_job_dropped(item, "queue_full")
                if isinstance(item, VehicleFinalizeJob):
                    self._clear_finalize_queued(item)
        if evicted is None:
            return False
        self._dropped_jobs += 1
        self._mark_job_dropped(evicted, "queue_full")
        return True

    def _clear_finalize_queued(self, job: VehicleFinalizeJob) -> None:
        with self._lock:
            state = self._states.get(job.key)
            if state is not None and not state.event_sent:
                state.finalize_queued = False

    def _mark_job_dropped(self, job: object, reason: str = "dropped") -> None:
        if isinstance(job, VehicleFinalizeJob):
            self._clear_finalize_queued(job)
            return
        if not isinstance(job, VehicleAPIJob):
            return
        with self._lock:
            state = self._states.get(job.key)
            if state is not None:
                state.in_flight = False
                state.capture_due = False
                # A dropped job never reached the API, so its attempt must not
                # count against max_plate_attempts. Keep last_request_at so the
                # same track waits plate_request_interval before trying again.
                if job.needs_plate and state.plate_attempts > 0:
                    state.plate_attempts -= 1
                state.last_request_at = time.time()
                if job.priority and state.exit_capture_attempts < 2:
                    # Queue rejected the exit capture. Try once more after
                    # plate_request_interval, then drop the track.
                    state.exit_capture_sent = False
        cache = self.snapshot_cache
        if cache is not None:
            cache.release(job.snapshot_key)
        _print_event_status("skipped", job.camera_name, job.object_id, reason)

    def drop_job(self, job: VehicleAPIJob) -> None:
        """Callback for the JPEG branch when the capture queue is full."""
        self._mark_job_dropped(job, "jpeg_queue_full")

    def touch_tracks(
        self,
        camera: CameraConfig,
        tracked_dict: dict[int, list],
        frame_shape=None,
    ) -> None:
        """Refresh track liveness from the bbox probe (every frame).

        The capture branch may run below camera frame rate, so last_seen must
        not depend on it. Skips the frame when the event lock is busy.
        """
        if not camera or not camera.code:
            return
        if not self._lock.acquire(blocking=False):
            return
        try:
            camera_code = str(camera.code)
            now = time.time()
            for object_id, bbox in (tracked_dict or {}).items():
                if not bbox or len(bbox) < 6:
                    continue
                state = self._states.get((camera_code, str(object_id)))
                if state is not None:
                    state.last_seen = now
                    state.last_bbox = list(bbox[:4])
        finally:
            self._lock.release()

    def stats(self) -> dict:
        with self._lock:
            return {
                "queue": self._queue.qsize(),
                "states": len(self._states),
                "sent_keys": len(self._sent_keys),
                "dropped": self._dropped_jobs,
            }

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._submit_slots.acquire()
            executor = self._executor
            if executor is None:
                self._mark_job_dropped(job, "executor_stopped")
                self._queue.task_done()
                self._submit_slots.release()
                continue
            try:
                future = executor.submit(self._handle_job, job)
            except RuntimeError:
                self._mark_job_dropped(job, "executor_submit_failed")
                self._queue.task_done()
                self._submit_slots.release()
                continue
            future.add_done_callback(self._finish_job)

    def _finish_job(self, future: concurrent.futures.Future) -> None:
        try:
            future.result()
        except Exception as e:
            tlog("zone_flow", f"Vehicle event processor error={e}")
        finally:
            self._queue.task_done()
            self._submit_slots.release()

    def _handle_job(self, job: object) -> None:
        if isinstance(job, VehicleAPIJob):
            self._handle_api_job(job)
        elif isinstance(job, VehicleFinalizeJob):
            self._handle_finalize_job(job)

    def _handle_api_job(self, job: VehicleAPIJob) -> None:
        try:
            self._handle_api_job_body(job)
        finally:
            cache = self.snapshot_cache
            if cache is not None:
                cache.release(job.snapshot_key)

    def _handle_api_job_body(self, job: VehicleAPIJob) -> None:
        vehicle_crop = job.crop_bgr if job.crop_bgr is not None else rgba_to_bgr(job.crop_rgba)
        if vehicle_crop is None:
            _print_event_status("skipped", job.camera_name, job.object_id, "no_vehicle_crop")
            self._finish_api_job_without_result(job)
            return

        snapshot_jpeg = job.snapshot_jpeg
        if snapshot_jpeg is None and job.needs_full_frame:
            frame_bgr = rgba_to_bgr(job.full_frame_rgba)
            if frame_bgr is not None:
                snapshot_jpeg = encode_jpeg_under_limit(
                    annotate_bbox(frame_bgr, job.crop_bbox or job.draw_bbox or job.bbox),
                    max_bytes=vehicleAPIConfig.max_image_bytes,
                    quality=vehicleAPIConfig.jpeg_quality,
                )

        bcs = None
        plate = None
        helmet_overload = None
        plate_api_bgr = None
        if self._recognize_enabled():
            bcs_input = resize_bgr_to_size(vehicle_crop, vehicleAPIConfig.bcs_image_size)
            plate_input = vehicle_crop
            try:
                bcs, plate, helmet_overload, plate_api_bgr = self._call_vehicle_apis(job, bcs_input, plate_input)
            except Exception as e:
                tlog("zone_flow", f"Vehicle API dispatch error={e} camera={job.camera_code} object={job.object_id}")
                bcs = None
                plate = None
                helmet_overload = None
        plate_crop_result = None
        new_plate_valid = _is_valid_plate_text(_plate_text_from_result(plate))
        if plate_api_bgr is not None and isinstance(plate, dict):
            warped_plate = warp_plate_from_result(plate_api_bgr, plate)
            plate_crop_result = warped_plate if warped_plate is not None else crop_plate_from_result(plate_api_bgr, plate)
            if plate_crop_result is not None:
                plate_crop_result = upscale_plate_crop(plate_crop_result, vehicle_crop)
            # if warped_plate is not None:
            #     _save_warped_plate(plate_crop_result, job, _plate_text_from_result(plate))
        _save_helmet_overload_crops(vehicle_crop, job, helmet_overload)
        crop_jpeg = None
        if plate_crop_result is not None:
            crop_jpeg = encode_jpeg_under_limit(
                plate_crop_result,
                max_bytes=vehicleAPIConfig.max_image_bytes,
                quality=vehicleAPIConfig.jpeg_quality,
            )

        encode_snapshot = bool(
            new_plate_valid
            and crop_jpeg
            and plate_crop_result is not None
            and job.snapshot_key is not None
        )
        if not encode_snapshot and self._send_all_events() and job.snapshot_key is not None:
            with self._lock:
                existing = self._states.get(job.key)
                encode_snapshot = (
                    existing is not None
                    and existing.full_frame_jpeg is None
                    and not self._has_complete_plate_candidate(existing)
                )
        cache = self.snapshot_cache
        if encode_snapshot and cache is not None and job.snapshot_key is not None:
            snapshot_jpeg = cache.encode(job.snapshot_key)
            if snapshot_jpeg:
                snapshot_jpeg = annotate_jpeg_bbox(
                    snapshot_jpeg,
                    job.draw_bbox or job.bbox,
                    source_size=(
                        int(paramConfig.streammux.width),
                        int(paramConfig.streammux.height),
                    ),
                    quality=vehicleAPIConfig.jpeg_quality,
                    max_bytes=vehicleAPIConfig.max_image_bytes,
                )

        should_publish = False
        force_publish = False
        with self._lock:
            state = self._states.get(job.key)
            if state is None:
                return

            # A plate result, its crop and its full frame are one indivisible
            # candidate. Never mix fields produced by different API attempts.
            candidate_complete = bool(
                new_plate_valid
                and snapshot_jpeg
            )
            if candidate_complete:
                new_plate_conf = _confidence(plate, ("confidence", "plate_confidence"))
                current_plate_conf = _confidence(state.plate, ("confidence", "plate_confidence"))
                if not self._has_complete_plate_candidate(state) or new_plate_conf >= current_plate_conf:
                    state.plate = plate
                    state.crop_jpeg = crop_jpeg
                    state.full_frame_jpeg = snapshot_jpeg
                    state.event_frame_at = job.timestamp
            elif snapshot_jpeg and not self._has_complete_plate_candidate(state):
                # Fallback is also an atomic attempt: full frame and optional
                # plate crop always originate from this same API request.
                state.plate = None
                state.crop_jpeg = crop_jpeg
                state.full_frame_jpeg = snapshot_jpeg
                state.event_frame_at = job.timestamp
            if bcs and _confidence(bcs, ("brand_confidence", "vehicle_color_confidence", "vehicle_seat_confidence")) >= _confidence(
                state.bcs,
                ("brand_confidence", "vehicle_color_confidence", "vehicle_seat_confidence"),
            ):
                state.bcs = bcs
            if helmet_overload and _helmet_overload_confidence(helmet_overload) >= _helmet_overload_confidence(state.helmet_overload):
                state.helmet_overload = helmet_overload

            state.in_flight = False
            if state.left_zone:
                if self._has_complete_plate_candidate(state):
                    force_publish = not state.event_sent
                elif self._send_all_events() and state.full_frame_jpeg:
                    force_publish = not state.event_sent
                elif self._keep_for_exit_retry(state):
                    pass
                else:
                    _print_event_status("skipped", state.camera_name, state.object_id, "left_zone_no_plate")
                    self._states.pop(job.key, None)
                    return
            else:
                should_publish = (
                    not state.direction_enabled
                    and self._should_publish_now(state)
                    and not state.event_sent
                )
            tlog(
                "zone_flow",
                f"Vehicle API results camera={job.camera_code} object={job.object_id} "
                f"bcs={bool(state.bcs)} plate={bool(state.plate)} "
                f"helmet_overload={bool(state.helmet_overload)} violation={self._violation_type_from_state(state)} "
                f"plate_attempts={state.plate_attempts}/{self._max_plate_attempts} publish={should_publish}",
            )

        if should_publish:
            self._publish_event(job.key, force=False)
        elif force_publish:
            self._publish_event(job.key, force=True)

    def _finish_api_job_without_result(self, job: VehicleAPIJob) -> None:
        finalize_after = False
        force_publish = False
        with self._lock:
            state = self._states.get(job.key)
            if state is not None:
                if state.left_zone:
                    state.in_flight = False
                    if self._send_all_events() and state.full_frame_jpeg:
                        force_publish = not state.event_sent
                    elif self._keep_for_exit_retry(state):
                        return
                    else:
                        _print_event_status("skipped", state.camera_name, state.object_id, "left_zone_no_plate")
                        self._states.pop(job.key, None)
                        return
                state.in_flight = False
                finalize_after = state.finalize_queued and time.time() - state.last_seen >= vehicleAPIConfig.absent_timeout
        if force_publish or finalize_after:
            self._publish_event(job.key, force=True)

    def _should_call_helmet_overload(self, job: VehicleAPIJob) -> bool:
        if not _is_motorcycle_label(job.vehicle_type):
            return False
        return self._helmet_overload_rules_enabled(job.camera_id, job.camera_code)

    def _helmet_overload_rules_enabled(self, camera_id: str, camera_code: str) -> bool:
        return (
            violationConfig.is_enabled("NO_HELMET", camera_id, camera_code)
            or violationConfig.is_enabled("OVERLOAD_PASSENGER", camera_id, camera_code)
        )

    def _violation_type_from_result(self, job: VehicleAPIJob, result: Optional[dict[str, Any]]) -> Optional[str]:
        if _is_no_helmet(result) and violationConfig.is_enabled("NO_HELMET", job.camera_id, job.camera_code):
            return "NO_HELMET"
        if _is_overload(result) and violationConfig.is_enabled("OVERLOAD_PASSENGER", job.camera_id, job.camera_code):
            return "OVERLOAD_PASSENGER"
        return None

    def _violation_type_from_state(self, state: VehicleTrackState) -> Optional[str]:
        if _is_no_helmet(state.helmet_overload) and violationConfig.is_enabled(
            "NO_HELMET",
            state.camera_id,
            state.camera_code,
        ):
            return "NO_HELMET"
        if _is_overload(state.helmet_overload) and violationConfig.is_enabled(
            "OVERLOAD_PASSENGER",
            state.camera_id,
            state.camera_code,
        ):
            return "OVERLOAD_PASSENGER"
        return None

    def _keep_for_exit_retry(self, state: VehicleTrackState) -> bool:
        """A failed read after the vehicle left may try once more, 0.5s later."""
        if not self._send_all_events() or state.full_frame_jpeg or state.event_sent:
            return False
        if state.exit_capture_attempts >= 2:
            return False
        state.exit_capture_sent = False
        state.last_request_at = time.time()
        return True

    def _aux_apis_due(self, job: VehicleAPIJob) -> bool:
        """Helmet runs after a plate exists, or on the last attempt."""
        if not job.needs_plate:
            return True
        with self._lock:
            state = self._states.get(job.key)
            if state is None:
                return False
            if self._has_valid_plate(state):
                return True
            return (
                self._max_plate_attempts > 0
                and state.plate_attempts >= self._max_plate_attempts
            )

    def _bcs_due(self, job: VehicleAPIJob) -> bool:
        """Cars send brand/color with the first crop, in parallel with plate."""
        if not _is_car_label(job.vehicle_type):
            return False
        with self._lock:
            state = self._states.get(job.key)
            return state is None or not state.bcs

    def _call_vehicle_apis(self, job: VehicleAPIJob, bcs_input, plate_input):
        plate_content = None
        plate_api_bgr = None
        if job.needs_plate:
            plate_content, plate_api_bgr = encode_jpeg_for_api(
                plate_input,
                max_bytes=vehicleAPIConfig.max_image_bytes,
                quality=vehicleAPIConfig.jpeg_quality,
                keep_geometry=True,
            )
        call_aux = self._aux_apis_due(job)
        call_bcs = self._bcs_due(job)
        api_executor = self._api_executor
        if api_executor is None:
            bcs = None
            if call_bcs:
                bcs = _payload(self._client.classify_bcs(job.camera_id, job.object_id, bcs_input))
            helmet_overload = None
            if call_aux and self._should_call_helmet_overload(job):
                helmet_overload = _payload(
                    self._client.classify_helmet_overload(job.camera_id, job.object_id, plate_input)
                )
            plate = None
            if plate_content:
                plate = _payload(
                    self._client.recognize_plate_jpeg(job.camera_id, job.object_id, plate_content)
                )
            return bcs, plate, helmet_overload, plate_api_bgr

        bcs_future = None
        if call_bcs:
            bcs_future = api_executor.submit(self._client.classify_bcs, job.camera_id, job.object_id, bcs_input)
        helmet_overload_future = None
        if call_aux and self._should_call_helmet_overload(job):
            helmet_overload_future = api_executor.submit(
                self._client.classify_helmet_overload,
                job.camera_id,
                job.object_id,
                plate_input,
            )
        plate_future = None
        if plate_content:
            plate_future = api_executor.submit(
                self._client.recognize_plate_jpeg,
                job.camera_id,
                job.object_id,
                plate_content,
            )
        bcs = _payload(bcs_future.result()) if bcs_future is not None else None
        helmet_overload = _payload(helmet_overload_future.result()) if helmet_overload_future is not None else None
        plate = _payload(plate_future.result()) if plate_future is not None else None
        return bcs, plate, helmet_overload, plate_api_bgr

    def _handle_finalize_job(self, job: VehicleFinalizeJob) -> None:
        with self._lock:
            state = self._states.get(job.key)
            if state is None:
                return
            if state.in_flight:
                state.finalize_queued = True
                return
            if not job.force and time.time() - state.last_seen < vehicleAPIConfig.absent_timeout:
                state.finalize_queued = False
                return

        self._publish_event(job.key, force=True)

    def _publish_event(self, key: tuple[str, str], *, force: bool) -> None:
        snapshot_content = None
        crop_content = None
        upload_camera_id = None
        plate_cache_key = None
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return
            if state.publishing:
                if force:
                    state.finalize_queued = True
                return
            if state.event_sent:
                if force:
                    self._states.pop(key, None)
                return
            has_plate_candidate = self._has_complete_plate_candidate(state)
            allow_without_plate = bool(
                force
                and self._send_all_events()
                and state.full_frame_jpeg
            )
            if not has_plate_candidate and not allow_without_plate:
                if force:
                    _print_event_status("skipped", state.camera_name, state.object_id, "incomplete_plate_candidate")
                    self._states.pop(key, None)
                return
            plate_cache_key = self._plate_cache_key(state)
            sent_at = self._sent_plates.get(plate_cache_key) if plate_cache_key else None
            if (
                plate_cache_key in self._publishing_plates
                or (
                    sent_at is not None
                    and self._plate_dedupe_ttl > 0
                    and time.time() - sent_at < self._plate_dedupe_ttl
                )
            ):
                _print_event_status("skipped", state.camera_name, state.object_id, "duplicate_plate")
                self._sent_keys[key] = time.time()
                if force:
                    self._states.pop(key, None)
                else:
                    state.event_sent = True
                return

            state.publishing = True
            if plate_cache_key:
                self._publishing_plates.add(plate_cache_key)
            if state.full_frame_jpeg and not state.snapshot_url:
                snapshot_content = state.full_frame_jpeg
            if state.crop_jpeg and not state.snapshot_base64:
                crop_content = state.crop_jpeg
            upload_camera_key = state.camera_id or state.camera_code

        snapshot_url, crop_url = self._upload_evidence(
            snapshot_content,
            crop_content,
            upload_camera_key,
        )

        with self._lock:
            state = self._states.get(key)
            if state is None:
                if plate_cache_key:
                    self._publishing_plates.discard(plate_cache_key)
                return
            if snapshot_url and not state.snapshot_url:
                state.snapshot_url = snapshot_url
            if crop_url and not state.snapshot_base64:
                state.snapshot_base64 = crop_url
            if state.event_sent:
                state.publishing = False
                if plate_cache_key:
                    self._publishing_plates.discard(plate_cache_key)
                if force:
                    self._states.pop(key, None)
                return
            has_plate_candidate = self._has_complete_plate_candidate(state)
            allow_without_plate = bool(
                force
                and self._send_all_events()
                and state.full_frame_jpeg
            )
            if not has_plate_candidate and not allow_without_plate:
                state.publishing = False
                if plate_cache_key:
                    self._publishing_plates.discard(plate_cache_key)
                return
            images_complete = bool(
                state.snapshot_url
                and (not state.crop_jpeg or state.snapshot_base64)
            )
            if not images_complete:
                state.publishing = False
                if plate_cache_key:
                    self._publishing_plates.discard(plate_cache_key)
                _print_event_status("delayed", state.camera_name, state.object_id, "image_upload_incomplete")
                self._schedule_publish_retry(key)
                return
            body = self._build_event_body(state)
            camera_name = state.camera_name
            object_label = body.get("entity_id", state.object_id)

        if self._publisher.enqueue(body, camera_name=camera_name, object_id=object_label):
            with self._lock:
                sent_at = time.time()
                self._sent_keys[key] = sent_at
                if plate_cache_key:
                    self._sent_plates[plate_cache_key] = sent_at
                    self._publishing_plates.discard(plate_cache_key)
                current_state = self._states.get(key)
                if current_state is not None:
                    if not plate_cache_key and current_state.last_bbox:
                        self._remember_no_plate_region(
                            current_state.camera_code,
                            current_state.last_bbox,
                            sent_at,
                        )
                    if force:
                        self._states.pop(key, None)
                    else:
                        current_state.event_sent = True
                        current_state.publishing = False
            return
        with self._lock:
            if plate_cache_key:
                self._publishing_plates.discard(plate_cache_key)
            current_state = self._states.get(key)
            if current_state is not None:
                current_state.publishing = False
                _print_event_status("skipped", current_state.camera_name, current_state.object_id, "publisher_enqueue_failed")
        tlog("zone_flow", f"Vehicle event enqueue failed camera_id={body.get('camera_id')} object={body.get('entity_id')}")

    def _upload_evidence(
        self,
        snapshot_content: Optional[bytes],
        crop_content: Optional[bytes],
        camera_key,
    ) -> tuple[Optional[str], Optional[str]]:
        """Upload the two evidence images side by side.

        Uploading them one after the other costs ~2 x storage latency and is
        what fills the processor queue. Falls back to serial calls when the
        executor is not running (shutdown or before start).
        """
        if not snapshot_content and not crop_content:
            return None, None
        executor = self._upload_executor
        if executor is None:
            return (
                _upload_jpeg_with_retries(snapshot_content, camera_key),
                _upload_jpeg_with_retries(crop_content, camera_key),
            )
        snapshot_future = (
            executor.submit(_upload_jpeg_with_retries, snapshot_content, camera_key)
            if snapshot_content
            else None
        )
        crop_future = (
            executor.submit(_upload_jpeg_with_retries, crop_content, camera_key)
            if crop_content
            else None
        )
        snapshot_url = snapshot_future.result() if snapshot_future is not None else None
        crop_url = crop_future.result() if crop_future is not None else None
        return snapshot_url, crop_url

    def _schedule_publish_retry(self, key: tuple[str, str]) -> None:
        with self._lock:
            state = self._states.get(key)
            if (
                state is None
                or state.event_sent
                or state.publish_retry_scheduled
                or self._stop_event.is_set()
            ):
                return
            state.publish_retry_scheduled = True
            state.publish_attempts += 1
            attempt = state.publish_attempts

        delay = min(30.0, 0.5 * (2 ** min(attempt - 1, 6)))

        def retry() -> None:
            with self._lock:
                current = self._states.get(key)
                if current is None:
                    return
                current.publish_retry_scheduled = False
                if current.event_sent or self._stop_event.is_set():
                    return
                current.finalize_queued = True
            self._enqueue(VehicleFinalizeJob(key=key, force=True))

        timer = threading.Timer(delay, retry)
        timer.daemon = True
        timer.start()

    def _has_publishable_data(self, state: VehicleTrackState) -> bool:
        return self._has_complete_plate_candidate(state)

    @staticmethod
    def _send_all_events() -> bool:
        return bool(paramConfig.event.send_all_events)

    @staticmethod
    def _recognize_enabled() -> bool:
        return bool(paramConfig.event.recognize)

    def _needs_full_frame(self, needs_plate: bool, state: VehicleTrackState) -> bool:
        if not self._recognize_enabled():
            return True
        if not needs_plate:
            return False
        attempt = int(state.plate_attempts)
        if attempt <= 1:
            return True
        return self._max_plate_attempts > 0 and attempt >= self._max_plate_attempts

    def _has_complete_plate_candidate(self, state: VehicleTrackState) -> bool:
        return bool(
            self._has_valid_plate(state)
            and state.full_frame_jpeg
        )

    def _has_valid_plate(self, state: VehicleTrackState) -> bool:
        return _is_valid_plate_text(_plate_text_from_result(state.plate))

    def _cap_states_locked(self) -> None:
        overflow = len(self._states) - self._max_states
        if overflow <= 0:
            return
        idle = sorted(
            (
                (state.last_seen, key)
                for key, state in self._states.items()
                if not state.in_flight and not state.publishing
            ),
            key=lambda item: item[0],
        )
        for _, key in idle[:overflow]:
            state = self._states.pop(key, None)
            if state is not None:
                print(
                    f"VEHICLE_EVENT dropped camera={state.camera_name} "
                    f"object={state.object_id} reason=state_cap",
                    flush=True,
                )

    def _touch_no_plate_region(
        self,
        camera_code: str,
        bbox: list,
        seen_at: float,
    ) -> bool:
        if self._no_plate_dedupe_ttl <= 0:
            return False
        for region in self._no_plate_regions:
            if region.camera_code != camera_code:
                continue
            if _bbox_iou(region.bbox, bbox) < 0.6:
                continue
            region.bbox = list(bbox[:4])
            region.last_seen = seen_at
            return True
        return False

    def _remember_no_plate_region(
        self,
        camera_code: str,
        bbox: list,
        seen_at: float,
    ) -> None:
        if self._no_plate_dedupe_ttl <= 0:
            return
        if not self._touch_no_plate_region(camera_code, bbox, seen_at):
            self._no_plate_regions.append(
                NoPlateRegion(
                    camera_code=camera_code,
                    bbox=list(bbox[:4]),
                    last_seen=seen_at,
                )
            )

    @staticmethod
    def _plate_cache_key(state: VehicleTrackState) -> Optional[tuple[str, str]]:
        plate_text = _plate_text_from_result(state.plate)
        if not _is_valid_plate_text(plate_text):
            return None
        normalized = re.sub(r"[^A-Z0-9]", "", str(plate_text).upper())
        if not normalized:
            return None
        camera_key = str(state.camera_id or state.camera_code)
        return camera_key, normalized

    def _should_publish_now(self, state: VehicleTrackState) -> bool:
        if not self._has_valid_plate(state):
            return False
        if self._violation_type_from_state(state) is not None:
            return True
        if _is_motorcycle_label(state.vehicle_type) and self._helmet_overload_rules_enabled(
            state.camera_id,
            state.camera_code,
        ):
            return False
        return True

    def _build_event_body(self, state: VehicleTrackState) -> dict:
        bcs = state.bcs or {}
        plate = state.plate or {}
        plate_text = _plate_text_from_result(plate) or ""
        plate_status = "DETECTED" if plate_text else "NOT_DETECTED"
        is_motorcycle = _is_motorcycle_label(state.vehicle_type)
        manufacturer = None if is_motorcycle else _upper_or_none(_first_value(bcs, "brand", "manufacturer", "brand_name"))
        car_type = None if is_motorcycle else _car_type_from_bcs(bcs)
        vehicle = {
            "license_plate": {
                "text": plate_text,
                "status": plate_status,
                "plate_color": _upper_or_none(
                    _first_value(plate, "license_plate_color", "plate_color", "color")
                ),
            },
            "vehicle_type": _vehicle_type_spec(state.vehicle_type),
            "car_type": car_type,
            "manufacturer": manufacturer,
            "color": _upper_or_none(_first_value(bcs, "vehicle_color", "color")),
        }
        payload: dict[str, Any] = {"vehicle": vehicle}
        direction = state.last_direction or state.entry_direction
        if direction:
            payload["direction"] = direction
        violation_type_code = self._violation_type_from_state(state)
        if violation_type_code:
            payload["violation_type_code"] = violation_type_code
            payload["violation_evidence"] = self._violation_evidence(violation_type_code)

        body: dict[str, Any] = {
            "ai_modules": mqttConfig.ai_module,
            "camera_id": state.camera_id,
            "event_time": _event_time_iso(state.event_frame_at or state.last_seen),
            "entity_type": "VEHICLE",
            "entity_id": f"vehicle_{state.object_id}",
            "payload": payload,
            "snapshot_url": state.snapshot_url or "",
            "snapshot_base64": state.snapshot_base64 or "",
        }
        return body

    def _violation_evidence(self, violation_type_code: str) -> dict:
        if violation_type_code == "RED_LIGHT":
            return {"traffic_light_state": "red"}
        return {"road_type": "highway"}

    def _load_labels(self) -> dict[int, str]:
        labels: dict[int, str] = {}
        try:
            with open("resources/ds/labels.txt", "r", encoding="utf-8") as file:
                for index, line in enumerate(file):
                    value = line.strip()
                    if value:
                        labels[index] = value
        except OSError:
            pass
        return labels
