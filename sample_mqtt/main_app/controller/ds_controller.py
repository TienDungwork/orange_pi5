import configparser
import json
import os
import platform
import sys
import threading
import time
from fractions import Fraction
sys.path.append('../')
import gi
gi.require_version('Gst', '1.0')
from gi.repository import GLib, Gst
from ctypes import *
import pyds
import numpy as np
from ..models.param_config import paramConfig
from PyQt5.QtCore import QObject
from ..models import CameraConfig
from typing import Dict, List, Optional
from ..helpers.utils import build_zone_contours, filter_ids_inside_contours
from ..models.vehicle_api_config import vehicleAPIConfig
from ..services.event_jpeg_branch import EventJpegBranch
from ..services.frame_snapshot import FrameSnapshotCache
from ..services.mqtt_bbox import publish_bboxes
from ..services.vehicle_event_processor import VehicleEventProcessor


class _NvCreateParams(Structure):
    _fields_ = [
        ("gpuId", c_uint32),
        ("width", c_uint32),
        ("height", c_uint32),
        ("size", c_uint32),
        ("isContiguous", c_bool),
        ("colorFormat", c_int),
        ("layout", c_int),
        ("memType", c_int),
    ]


class _NvRect(Structure):
    _fields_ = [
        ("top", c_uint32),
        ("left", c_uint32),
        ("width", c_uint32),
        ("height", c_uint32),
    ]


class _NvTransformParams(Structure):
    _fields_ = [
        ("transform_flag", c_uint32),
        ("transform_flip", c_int),
        ("transform_filter", c_int),
        ("src_rect", POINTER(_NvRect)),
        ("dst_rect", POINTER(_NvRect)),
    ]


class _NvSurfaceView(Structure):
    _fields_ = [
        ("gpuId", c_uint32),
        ("batchSize", c_uint32),
        ("numFilled", c_uint32),
        ("isContiguous", c_bool),
        ("memType", c_int),
        ("surfaceList", c_void_p),
        ("_reserved", c_void_p * 4),
    ]


class _GstMapInfo(Structure):
    _fields_ = [
        ("memory", c_void_p),
        ("flags", c_int),
        ("data", c_void_p),
        ("size", c_size_t),
        ("maxsize", c_size_t),
        ("user_data", c_void_p * 4),
        ("_gst_reserved", c_void_p * 4),
    ]


class DeepStreamPipeline(QObject):
    def __init__(self, cameras: List[CameraConfig]):
        super().__init__()
        self.cameras = cameras
        self.number_sources = len(cameras)
        self.active_cameras: List[CameraConfig] = []
        self.fps_streams = {}
        self.fps_last_times = {}
        self._last_frame_times: Dict[int, float] = {}
        now = time.perf_counter()
        self._stage_fps = {
            name: {
                "window": now,
                "frames": {},
                "infer": {},
                "gap_max": {},
                "prev": {},
            }
            for name in ("DETECT", "TRACK")
        }
        self._source_start_times: Dict[int, float] = {}
        self._streammux_input_times: Dict[int, dict] = {}
        self._mux_input_seen = set()
        self._streammux_batch_stats = self._new_streammux_batch_stats()
        self._streammux_timing_lock = threading.RLock()
        self._camera_lock = threading.RLock()
        self._source_lock = threading.RLock()
        self._source_bins: Dict[int, Gst.Element] = {}
        self._source_queues: Dict[int, Gst.Element] = {}
        self._source_scales: Dict[int, Gst.Element] = {}
        self._source_scale_caps: Dict[int, Gst.Element] = {}
        self._source_videorates: Dict[int, Gst.Element] = {}
        self._source_rate_filters: Dict[int, Gst.Element] = {}
        self._streammux_sinkpads: Dict[int, Gst.Pad] = {}
        self._process_fps = max(0.0, float(getattr(paramConfig.streammux, "process_fps", 0) or 0))
        self._source_reconnect_pending = set()
        self._zone_contour_cache: Dict[tuple, list] = {}
        self._last_track_confidence: Dict[tuple, float] = {}
        self._enable_timing_probe = os.getenv("DS_ENABLE_TIMING_PROBE", "0") == "1"
        self._stage_mark = None
        self._stage_ms: Dict[str, float] = {}
        self._stage_n: Dict[str, int] = {}
        self._rgba_ms = 0.0
        self._rgba_n = 0
        self._cam_frames: Dict[int, int] = {}
        self._lag_sum = 0.0
        self._lag_n = 0
        self._lag_max = 0.0
        self._lag_by_stream: Dict[int, list] = {}
        self._pending_snapshot_jobs: Dict[int, tuple] = {}
        self._pending_snapshot_pts: Dict[tuple[int, int], tuple] = {}
        self._crop_dst = None
        self._crop_dst_w = 0
        self._crop_dst_h = 0
        self.snapshot_cache = FrameSnapshotCache(
            width=1920,
            height=1080,
            quality=int(vehicleAPIConfig.jpeg_quality),
        )
        self._loop = None
        self._stop_requested = False
        self._fatal_lock = threading.RLock()
        self._pipeline_fatal_reason: Optional[str] = None
        self.vehicle_event_processor = VehicleEventProcessor()
        self.vehicle_event_processor.snapshot_cache = self.snapshot_cache
        self.event_jpeg = EventJpegBranch(
            self.vehicle_event_processor.submit_jobs,
            on_drop=self.vehicle_event_processor.drop_job,
            maxsize=vehicleAPIConfig.jpeg_queue_size,
            workers=vehicleAPIConfig.jpeg_workers,
        )

        # GStreamer elements
        self.pipeline = None
        self.streammux = None
        self.pgie = None
        self.tracker_tee = None
        self.event_queue = None
        self.tracker = None
        self.event_demux = None
        self.event_nvvidconv = None
        self.event_filter = None
        self.event_sink = None
        self.event_branches: list = []
        self.live_queue = None
        self.live_sink = None

        self.is_live = True
        self.camera_by_index = {camera.index: camera for camera in cameras}
        self.allowed_class_ids = {
            int(class_id) for class_id in getattr(paramConfig.model, "class_id", []) or []
        }

    def update_cameras(self, cameras: List[CameraConfig]):
        with self._camera_lock:
            self.cameras = cameras
            self.camera_by_index = {camera.index: camera for camera in cameras}
            self._zone_contour_cache.clear()

    def get_stalled_cameras(self, timeout_seconds: float) -> List[CameraConfig]:
        now = time.time()
        stalled: List[CameraConfig] = []
        with self._camera_lock:
            for camera in self.active_cameras:
                started_at = self._source_start_times.get(camera.index, now)
                last_frame_at = self._last_frame_times.get(camera.index, started_at)
                if now - last_frame_at >= timeout_seconds:
                    stalled.append(camera)
        return stalled

    def reconnect_camera(self, camera_index: int, reason: str = "") -> bool:
        with self._camera_lock:
            camera = self.camera_by_index.get(camera_index)
        if camera is None:
            print(f"Cannot reconnect unknown camera index={camera_index}")
            return False

        if self._loop is not None:
            with self._source_lock:
                if camera_index in self._source_reconnect_pending:
                    return True
                self._source_reconnect_pending.add(camera_index)
            GLib.idle_add(self._reconnect_camera_on_loop, camera, reason)
            return True

        return self._reconnect_camera_on_loop(camera, reason)

    def reconnect_cameras(self, cameras: List[CameraConfig], reason: str = "") -> None:
        for camera in cameras:
            if camera.index is None:
                continue
            print(
                f"RECONNECT_CAMERA name={camera.name or camera.code} "
                f"index={camera.index} reason={reason}"
            )
            self.reconnect_camera(camera.index, reason)

    def _mark_fatal_error(self, reason: str) -> None:
        with self._fatal_lock:
            if self._pipeline_fatal_reason is None:
                self._pipeline_fatal_reason = reason
        print(f"PIPELINE_FATAL_ERROR reason={reason}")

    def get_fatal_exit_reason(self) -> Optional[str]:
        with self._fatal_lock:
            return self._pipeline_fatal_reason

    @staticmethod
    def _is_unrecoverable_bus_error(err, debug: str, camera_index: Optional[int]) -> bool:
        text = f"{err} {debug}".lower()
        unrecoverable_markers = (
            "cuda",
            "illegal memory",
            "illegal address",
            "nvinfer",
            "nvbuf",
            "failed to allocate",
            "buffer transform failed",
            "internal data stream",
            "streaming stopped",
        )
        if any(marker in text for marker in unrecoverable_markers):
            return True
        return camera_index is None

    def stop(self):
        self._stop_requested = True
        try:
            if self.pipeline:
                self.pipeline.set_state(Gst.State.NULL)
        except Exception:
            pass
        try:
            if self._loop:
                self._loop.quit()
        except Exception:
            pass

    def _is_valid_uri(self, uri: str) -> bool:
        if not uri:
            return False
        return uri.startswith("rtsp://") or uri.startswith("rtmp://")

    def print_fps(self, stream_index, cur_frame_num):
        t = time.time()
        if stream_index not in self.fps_streams:
            self.fps_streams[stream_index] = {'last_frame': 0, 'last_time': t, 'fps': 0.0}
            self.fps_last_times[stream_index] = t
            return
        elapsed = t - self.fps_streams[stream_index]['last_time']
        if elapsed >= 1.0:
            frames = cur_frame_num - self.fps_streams[stream_index]['last_frame']
            fps = frames / elapsed
            self.fps_streams[stream_index]['fps'] = fps
            self.fps_streams[stream_index]['last_frame'] = cur_frame_num
            self.fps_streams[stream_index]['last_time'] = t
        self.fps_last_times[stream_index] = t

    def _note_stage_fps(self, stage: str, stream_index: int, inferred: bool) -> None:
        """Count frames leaving detect or tracker, and the longest hole between them."""
        bucket = self._stage_fps[stage]
        now = time.perf_counter()
        prev = bucket["prev"].get(stream_index)
        if prev is not None:
            gap = now - prev
            if gap > bucket["gap_max"].get(stream_index, 0.0):
                bucket["gap_max"][stream_index] = gap
        bucket["prev"][stream_index] = now
        bucket["frames"][stream_index] = bucket["frames"].get(stream_index, 0) + 1
        if inferred:
            bucket["infer"][stream_index] = bucket["infer"].get(stream_index, 0) + 1
        elapsed = now - bucket["window"]
        if elapsed < 5.0:
            return
        parts = []
        for idx, frames in sorted(bucket["frames"].items()):
            camera = self.camera_by_index.get(idx)
            label = (camera.code or camera.name or str(idx)) if camera else str(idx)
            infer = bucket["infer"].get(idx, 0)
            gap_ms = bucket["gap_max"].get(idx, 0.0) * 1000.0
            parts.append(
                f"{label}:out={frames / elapsed:.1f} infer={infer / elapsed:.1f} gap={gap_ms:.0f}ms"
            )
        print(f"{stage}_FPS {' '.join(parts)}", flush=True)
        bucket["window"] = now
        bucket["frames"].clear()
        bucket["infer"].clear()
        bucket["gap_max"].clear()

    def _new_streammux_batch_stats(self):
        return {
            "window_start": time.perf_counter(),
            "batches": 0,
            "frames": 0,
            "min_batch": None,
            "max_batch": 0,
            "collect_ms_total": 0.0,
            "collect_ms_count": 0,
            "collect_ms_max": 0.0,
            "last_batch": 0,
            "last_streams": [],
            "seen_out": set(),
        }

    def _buffer_pts(self, gst_buffer):
        pts = getattr(gst_buffer, "pts", None)
        if pts is None or pts == Gst.CLOCK_TIME_NONE:
            return None
        return int(pts)

    def _frame_pts(self, frame_meta):
        pts = getattr(frame_meta, "buf_pts", None)
        if pts is None or pts == Gst.CLOCK_TIME_NONE:
            return None
        return int(pts)

    def streammux_sink_pad_buffer_probe(self, pad, info, stream_index):
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        pts = self._buffer_pts(gst_buffer)
        self._note_source_lag(gst_buffer, int(stream_index))
        if pts is None:
            return Gst.PadProbeReturn.OK

        now = time.perf_counter()
        stream_index = int(stream_index)
        with self._streammux_timing_lock:
            self._mux_input_seen.add(stream_index)
            input_times = self._streammux_input_times.setdefault(stream_index, {})
            input_times[pts] = now
            while len(input_times) > 256:
                input_times.pop(next(iter(input_times)))

        return Gst.PadProbeReturn.OK

    def _pop_streammux_input_time(self, stream_index: int, pts):
        if pts is None:
            return None
        input_times = self._streammux_input_times.get(stream_index)
        if not input_times:
            return None
        return input_times.pop(pts, None)

    def _note_source_lag(self, gst_buffer, stream_index: int = -1) -> None:
        if not self._enable_timing_probe or self.pipeline is None:
            return
        pts = self._buffer_pts(gst_buffer)
        clock = self.pipeline.get_clock()
        if pts is None or clock is None:
            return
        base = self.pipeline.get_base_time()
        now = clock.get_time()
        if now in (None, Gst.CLOCK_TIME_NONE) or base in (None, Gst.CLOCK_TIME_NONE):
            return
        lag_ms = (int(now) - int(base) - int(pts)) / 1e6
        if lag_ms < -10000 or lag_ms > 600000:
            return
        self._lag_sum += lag_ms
        self._lag_n += 1
        if lag_ms > self._lag_max:
            self._lag_max = lag_ms
        if stream_index >= 0:
            bucket = self._lag_by_stream.setdefault(stream_index, [0.0, 0, 0.0])
            bucket[0] += lag_ms
            bucket[1] += 1
            if lag_ms > bucket[2]:
                bucket[2] = lag_ms

    def _record_streammux_batch(self, batch_size: int, streams: List[int], collect_ms):
        stats = self._streammux_batch_stats
        stats["batches"] += 1
        stats["frames"] += batch_size
        stats["last_batch"] = batch_size
        stats["last_streams"] = streams
        stats["seen_out"].update(streams)
        stats["max_batch"] = max(stats["max_batch"], batch_size)
        if stats["min_batch"] is None:
            stats["min_batch"] = batch_size
        else:
            stats["min_batch"] = min(stats["min_batch"], batch_size)
        if collect_ms is not None:
            stats["collect_ms_total"] += collect_ms
            stats["collect_ms_count"] += 1
            stats["collect_ms_max"] = max(stats["collect_ms_max"], collect_ms)

        now = time.perf_counter()
        elapsed = now - stats["window_start"]
        if elapsed < 5.0:
            return

        def _names(indexes):
            labels = []
            for idx in sorted(indexes):
                camera = self.camera_by_index.get(idx)
                labels.append((camera.name or camera.code or str(idx)) if camera else str(idx))
            return labels

        incoming = set(self._mux_input_seen)
        outgoing = set(stats["seen_out"])
        missing_out = incoming - outgoing
        collect_avg = (
            stats["collect_ms_total"] / stats["collect_ms_count"]
            if stats["collect_ms_count"]
            else 0.0
        )
        stage_parts = []
        for key in sorted(self._stage_ms):
            count = self._stage_n.get(key, 0)
            if count:
                stage_parts.append(f"{key}={self._stage_ms[key] / count:.1f}ms")
        rgba_avg = self._rgba_ms / self._rgba_n if self._rgba_n else 0.0
        cam_parts = []
        for idx, frames in sorted(self._cam_frames.items()):
            camera = self.camera_by_index.get(idx)
            label = (camera.name or camera.code or str(idx)) if camera else str(idx)
            cam_parts.append(f"{label}:{frames / elapsed:.1f}")
        lag_avg = self._lag_sum / self._lag_n if self._lag_n else 0.0
        q_bufs = 0
        q_ms = 0.0
        for queue in self._source_queues.values():
            try:
                q_bufs = max(q_bufs, int(queue.get_property("current-level-buffers")))
                q_ms = max(q_ms, int(queue.get_property("current-level-time")) / 1e6)
            except Exception:
                pass
        evt_q = 0
        evt_q_jpeg = 0
        evt_states = 0
        evt_drop = 0
        evt_jpeg_w = 0
        evt_jpeg_done = 0
        try:
            evt_stats = self.vehicle_event_processor.stats()
            evt_q = int(evt_stats.get("queue", 0))
            evt_states = int(evt_stats.get("states", 0))
            evt_drop = int(evt_stats.get("dropped", 0))
        except Exception:
            pass
        try:
            jpeg_stats = self.event_jpeg.stats()
            evt_q_jpeg = int(jpeg_stats.get("queued", 0))
            evt_jpeg_w = int(jpeg_stats.get("workers", 0))
            evt_jpeg_done = int(jpeg_stats.get("encoded", 0))
            evt_drop += int(jpeg_stats.get("dropped", 0))
        except Exception:
            pass
        lag_parts = []
        for idx, (total, count, peak) in sorted(self._lag_by_stream.items()):
            if count <= 0:
                continue
            camera = self.camera_by_index.get(idx)
            label = (camera.code or camera.name or str(idx)) if camera else str(idx)
            lag_parts.append(f"{label}:{total / count:.0f}ms")
        if lag_parts:
            print(f"CAM_LAG {' '.join(lag_parts)}", flush=True)
        print(
            f"PIPE_STAGE fps={stats['batches'] / elapsed:.1f} "
            f"batch={stats['frames'] / max(stats['batches'], 1):.1f} "
            f"src_lag={lag_avg:.0f}ms max={self._lag_max:.0f}ms "
            f"mux_collect={collect_avg:.1f}ms "
            f"q_bufs={q_bufs} q_ms={q_ms:.0f} "
            f"evt_q={evt_q} evt_q_jpeg={evt_q_jpeg} evt_states={evt_states} "
            f"evt_w={evt_jpeg_w} evt_done={evt_jpeg_done} evt_drop={evt_drop} "
            f"rgba={rgba_avg:.1f}ms "
            f"{' '.join(stage_parts)}"
        )
        self._stage_ms.clear()
        self._stage_n.clear()
        self._rgba_ms = 0.0
        self._rgba_n = 0
        self._cam_frames.clear()
        self._lag_sum = 0.0
        self._lag_n = 0
        self._lag_max = 0.0
        self._lag_by_stream.clear()
        self._mux_input_seen.clear()
        self._streammux_batch_stats = self._new_streammux_batch_stats()

    def streammux_src_pad_buffer_probe(self, pad, info, u_data):
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        if not batch_meta:
            return Gst.PadProbeReturn.OK

        now = time.perf_counter()
        batch_size = 0
        streams = []
        input_arrivals = []
        frame_pts_values = []
        l_frame = batch_meta.frame_meta_list
        with self._streammux_timing_lock:
            while l_frame is not None:
                try:
                    frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"Error in streammux_src_pad_buffer_probe: {e}")
                    try:
                        l_frame = l_frame.next
                    except StopIteration:
                        break
                    continue

                stream_index = int(frame_meta.pad_index)
                batch_size += 1
                streams.append(stream_index)
                frame_pts = self._frame_pts(frame_meta)
                if frame_pts is not None:
                    frame_pts_values.append(frame_pts)
                input_arrived_at = self._pop_streammux_input_time(
                    stream_index,
                    frame_pts,
                )
                if input_arrived_at is not None:
                    input_arrivals.append(input_arrived_at)
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break

            collect_ms = None
            if input_arrivals:
                collect_ms = (now - min(input_arrivals)) * 1000.0
            elif len(frame_pts_values) >= 2:
                collect_ms = (max(frame_pts_values) - min(frame_pts_values)) / 1000000.0
            self._record_streammux_batch(batch_size, streams, collect_ms)
        self._mark_stage("mux")
        return Gst.PadProbeReturn.OK

    def _mark_stage(self, stage: str) -> None:
        if not self._enable_timing_probe:
            return
        now = time.perf_counter()
        prev = self._stage_mark
        self._stage_mark = (stage, now)
        if prev is None:
            return
        prev_stage, prev_t = prev
        if prev_stage == stage:
            return
        key = f"{prev_stage}->{stage}"
        self._stage_ms[key] = self._stage_ms.get(key, 0.0) + (now - prev_t) * 1000.0
        self._stage_n[key] = self._stage_n.get(key, 0) + 1

    def _camera_index_from_message(self, message):
        src = message.src
        with self._source_lock:
            source_bins = dict(self._source_bins)
        while src is not None:
            for camera_index, source_bin in source_bins.items():
                if src == source_bin:
                    return camera_index
            try:
                src = src.get_parent()
            except Exception:
                break
        return None


    def bus_call(self, bus, message, loop):
        t = message.type
        if t == Gst.MessageType.EOS:
            print("End-of-stream\n")
            if not self._stop_requested:
                self._mark_fatal_error("end-of-stream")
            loop.quit()
        elif t == Gst.MessageType.WARNING:
            return True
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print("Error: %s: %s\n" % (err, debug))
            if self._stop_requested:
                loop.quit()
                return True
            camera_index = self._camera_index_from_message(message)
            err_text = f"{err}: {debug}"
            if self._is_unrecoverable_bus_error(err, debug, camera_index):
                self._mark_fatal_error(err_text)
                loop.quit()
                return True
            if camera_index is not None:
                self.reconnect_camera(camera_index, f"bus error: {err}")
            else:
                self._mark_fatal_error(err_text)
                loop.quit()
        return True

    def _print_active_cameras(self):
        print(f"VALID_CAMERAS count={self.number_sources}")
        for camera in self.active_cameras:
            camera_name = camera.name or camera.code or camera.id or str(camera.index)
            print(f"VALID_CAMERA name={camera_name} rtsp={camera.rtsp}")

    def _frame_dimensions(self, frame_meta):
        width = int(getattr(frame_meta, "pipeline_width", 0) or 0)
        height = int(getattr(frame_meta, "pipeline_height", 0) or 0)
        if width <= 0:
            width = int(paramConfig.streammux.width)
        if height <= 0:
            height = int(paramConfig.streammux.height)
        return width, height

    @staticmethod
    def _bbox_from_rect(left, top, width, height, frame_w, frame_h, confidence, class_id):
        x1 = max(0.0, min(left, frame_w))
        y1 = max(0.0, min(top, frame_h))
        x2 = max(0.0, min(left + width, frame_w))
        y2 = max(0.0, min(top + height, frame_h))
        return [x1, y1, x2, y2, float(confidence), int(class_id)]

    def _bbox_from_obj_meta(self, obj_meta, frame_w, frame_h, *, bbox_source: str):
        class_id = int(obj_meta.class_id)
        confidence = float(obj_meta.confidence)
        if bbox_source == "detector":
            try:
                coords = obj_meta.detector_bbox_info.org_bbox_coords
                left = float(coords.left)
                top = float(coords.top)
                width = float(coords.width)
                height = float(coords.height)
                if width > 0 and height > 0:
                    return self._bbox_from_rect(
                        left, top, width, height, frame_w, frame_h, confidence, class_id
                    )
            except Exception:
                pass
        rect_params = obj_meta.rect_params
        return self._bbox_from_rect(
            float(rect_params.left),
            float(rect_params.top),
            float(rect_params.width),
            float(rect_params.height),
            frame_w,
            frame_h,
            confidence,
            class_id,
        )

    def _extract_objects(
        self,
        frame_meta,
        *,
        require_tracker_id: bool = False,
        min_confidence: Optional[float] = None,
        bbox_source: str = "track",
        include_tracked_only: bool = False,
        stream_index: Optional[int] = None,
    ):
        objects = {}
        object_index = 0
        l_obj = frame_meta.obj_meta_list
        frame_w, frame_h = self._frame_dimensions(frame_meta)
        conf_min = (
            float(paramConfig.model.min_confidence)
            if min_confidence is None
            else float(min_confidence)
        )
        conf_max = float(paramConfig.model.max_confidence)
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except Exception as e:
                print(f"Error in object extraction: {e}")
                try:
                    l_obj = l_obj.next
                except StopIteration:
                    break
                continue
            confidence = float(obj_meta.confidence)
            # nvinfer interval marks tracker-only frames with a negative confidence.
            tracked_only = confidence < 0.0
            object_id = int(getattr(obj_meta, "object_id", -1))
            invalid_id = object_id < 0 or object_id == 0xFFFFFFFFFFFFFFFF
            keep = False
            if tracked_only:
                if include_tracked_only and not invalid_id:
                    cached = self._last_track_confidence.get((stream_index, object_id))
                    confidence = conf_min if cached is None else cached
                    keep = True
            elif conf_min <= confidence <= conf_max:
                keep = True
                if not invalid_id and stream_index is not None:
                    self._last_track_confidence[(stream_index, object_id)] = confidence
            if keep:
                bbox = self._bbox_from_obj_meta(
                    obj_meta,
                    frame_w,
                    frame_h,
                    bbox_source=bbox_source,
                )
                if tracked_only:
                    bbox[4] = confidence
                # 1: tracker still has the ID, but the detector did not see it
                # this frame. Events may keep the ID. The overlay must not.
                bbox.append(1 if tracked_only else 0)
                if invalid_id:
                    if require_tracker_id:
                        try:
                            l_obj = l_obj.next
                        except StopIteration:
                            break
                        continue
                    object_id = object_index
                objects[object_id] = bbox
                object_index += 1
            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        if stream_index is not None:
            stale = [
                key
                for key in self._last_track_confidence
                if key[0] == stream_index and key[1] not in objects
            ]
            for key in stale:
                self._last_track_confidence.pop(key, None)
        return objects, frame_w, frame_h

    def _filter_objects_by_class(self, detected_dict: dict):
        return {
            k: v for k, v in (detected_dict or {}).items()
            if len(v) >= 6 and (
                not self.allowed_class_ids or int(v[5]) in self.allowed_class_ids
            )
        }

    def _filter_objects_for_camera(self, camera: CameraConfig, detected_dict: dict, frame_shape):
        filtered_dict = self._filter_objects_by_class(detected_dict)
        zones = list(getattr(camera, "zones", None) or [])
        if zones:
            contours = self._get_zone_contours(camera, zones, frame_shape)
            return filter_ids_inside_contours(filtered_dict, contours)
        return filtered_dict

    def _filter_zone_objects(self, camera: CameraConfig, detected_dict: dict, frame_shape):
        return self._filter_objects_for_camera(camera, detected_dict, frame_shape)

    def _get_zone_contours(self, camera: CameraConfig, zones: list, frame_shape):
        try:
            zones_key = json.dumps(zones, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            zones_key = repr(zones)
        key = (
            str(camera.code or camera.id or camera.index),
            int(frame_shape[0]),
            int(frame_shape[1]),
            zones_key,
        )
        contours = self._zone_contour_cache.get(key)
        if contours is None:
            contours = build_zone_contours(zones, frame_shape=frame_shape)
            if len(self._zone_contour_cache) >= 512:
                self._zone_contour_cache.pop(next(iter(self._zone_contour_cache)))
            self._zone_contour_cache[key] = contours
        return contours

    @staticmethod
    def _is_jetson() -> bool:
        return platform.machine() == "aarch64"

    def _rgba_batch_id(self, frame_meta) -> int:
        batch_attr = getattr(frame_meta, "batch_id", None)
        if batch_attr is not None:
            return int(batch_attr)
        return int(frame_meta.pad_index)

    def _nvbuf_mem_type(self) -> int:
        # dGPU: CUDA unified so Python can read frames on the CPU.
        # Jetson: NvBuf surface array. CUDA unified is not a valid NvBuf type there,
        # and mapped surfaces must be unmapped after the CPU copy.
        if self._is_jetson():
            return int(pyds.NVBUF_MEM_SURFACE_ARRAY)
        return int(pyds.NVBUF_MEM_CUDA_UNIFIED)

    def _get_rgba_surface(self, gst_buffer, frame_meta):
        try:
            batch_id = self._rgba_batch_id(frame_meta)
            frame_surface = pyds.get_nvds_buf_surface(hash(gst_buffer), batch_id)
            if not (hasattr(frame_surface, "ndim") and frame_surface.ndim == 3 and frame_surface.shape[2] == 4):
                if self._is_jetson():
                    self._unmap_rgba_surface(gst_buffer, frame_meta)
                return None
            return frame_surface
        except Exception:
            return None

    def _unmap_rgba_surface(self, gst_buffer, frame_meta):
        if not self._is_jetson():
            return
        try:
            pyds.unmap_nvds_buf_surface(hash(gst_buffer), self._rgba_batch_id(frame_meta))
        except Exception:
            pass

    def _copy_rgba_frame(self, frame_surface):
        try:
            return np.array(frame_surface, copy=True, order="C")
        except Exception:
            return None

    @staticmethod
    def _scale_bbox_to_surface(bbox: list, frame_shape, surface_shape) -> list:
        if not bbox or len(bbox) < 4 or not frame_shape or not surface_shape:
            return list(bbox[:6]) if bbox else bbox
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        surface_h, surface_w = int(surface_shape[0]), int(surface_shape[1])
        if frame_w <= 0 or frame_h <= 0 or surface_w <= 0 or surface_h <= 0:
            return list(bbox[:6])
        if frame_w == surface_w and frame_h == surface_h:
            return list(bbox[:6])
        sx = float(surface_w) / float(frame_w)
        sy = float(surface_h) / float(frame_h)
        x1, y1, x2, y2 = [float(value) for value in bbox[:4]]
        scaled = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
        if len(bbox) >= 6:
            return scaled + list(bbox[4:6])
        return scaled

    def _copy_rgba_crop(self, frame_surface, bbox):
        if frame_surface is None or not bbox or len(bbox) < 4:
            return None
        try:
            height, width = frame_surface.shape[:2]
            x1 = max(0, min(width - 1, int(float(bbox[0]))))
            y1 = max(0, min(height - 1, int(float(bbox[1]))))
            x2 = max(0, min(width, int(float(bbox[2]))))
            y2 = max(0, min(height, int(float(bbox[3]))))
            if x2 <= x1 or y2 <= y1:
                return None
            return np.array(frame_surface[y1:y2, x1:x2], copy=True, order="C")
        except Exception:
            return None

    def _nvbuf(self):
        libs = getattr(self, "_nvbuf_libs", None)
        if libs is not None:
            return libs
        surface = CDLL("libnvbufsurface.so")
        transform = CDLL("libnvbufsurftransform.so")
        gstreamer = CDLL("libgstreamer-1.0.so.0")
        surface.NvBufSurfaceCreate.argtypes = [POINTER(c_void_p), c_uint32, POINTER(_NvCreateParams)]
        surface.NvBufSurfaceCreate.restype = c_int
        surface.NvBufSurfaceDestroy.argtypes = [c_void_p]
        surface.NvBufSurfaceDestroy.restype = c_int
        surface.NvBufSurfaceMap.argtypes = [c_void_p, c_int, c_int, c_int]
        surface.NvBufSurfaceMap.restype = c_int
        surface.NvBufSurfaceUnMap.argtypes = [c_void_p, c_int, c_int]
        surface.NvBufSurfaceUnMap.restype = c_int
        surface.NvBufSurfaceSyncForCpu.argtypes = [c_void_p, c_int, c_int]
        surface.NvBufSurfaceSyncForCpu.restype = c_int
        transform.NvBufSurfTransform.argtypes = [c_void_p, c_void_p, POINTER(_NvTransformParams)]
        transform.NvBufSurfTransform.restype = c_int
        gstreamer.gst_buffer_map.argtypes = [c_void_p, POINTER(_GstMapInfo), c_int]
        gstreamer.gst_buffer_map.restype = c_int
        gstreamer.gst_buffer_unmap.argtypes = [c_void_p, POINTER(_GstMapInfo)]
        self._nvbuf_libs = (surface, transform, gstreamer)
        return self._nvbuf_libs

    def _destroy_crop_surface(self):
        dst = self._crop_dst
        self._crop_dst = None
        self._crop_dst_w = 0
        self._crop_dst_h = 0
        if dst:
            try:
                self._nvbuf()[0].NvBufSurfaceDestroy(dst)
            except Exception:
                pass

    def _ensure_crop_surface(self, width, height):
        width -= int(width) % 2
        height -= int(height) % 2
        if width < 2 or height < 2:
            return None
        if self._crop_dst and self._crop_dst_w >= width and self._crop_dst_h >= height:
            return self._crop_dst
        self._destroy_crop_surface()
        params = _NvCreateParams(0, width, height, 0, False, 19, 0, 4)
        holder = c_void_p()
        if self._nvbuf()[0].NvBufSurfaceCreate(byref(holder), 1, byref(params)) != 0 or not holder.value:
            return None
        self._crop_dst = holder.value
        c_uint32.from_address(self._crop_dst + 8).value = 1
        self._crop_dst_w = width
        self._crop_dst_h = height
        return self._crop_dst

    def _copy_gpu_crop(self, surface_ptr, batch_id, bbox, frame_shape):
        if not surface_ptr or not bbox or len(bbox) < 4:
            return None, None
        batch_size = c_uint32.from_address(surface_ptr + 4).value
        if batch_id < 0 or batch_id >= max(1, batch_size):
            batch_id = 0
        surface_list = c_void_p.from_address(surface_ptr + 24).value
        if not surface_list:
            return None, None
        params_ptr = surface_list + int(batch_id) * 384
        surface_w = c_uint32.from_address(params_ptr).value
        surface_h = c_uint32.from_address(params_ptr + 4).value
        if surface_w < 2 or surface_h < 2:
            return None, None
        scaled = self._scale_bbox_to_surface(list(bbox[:6]), frame_shape, (surface_h, surface_w, 4))
        left = max(0, int(float(scaled[0])))
        top = max(0, int(float(scaled[1])))
        right = min(int(surface_w), int(float(scaled[2])))
        bottom = min(int(surface_h), int(float(scaled[3])))
        left -= left % 2
        top -= top % 2
        width = right - left
        height = bottom - top
        width -= width % 2
        height -= height % 2
        if width < 2 or height < 2:
            return None, None
        dst = self._ensure_crop_surface(surface_w, surface_h)
        if not dst:
            return None, None
        view = _NvSurfaceView()
        view.gpuId = c_uint32.from_address(surface_ptr).value
        view.batchSize = 1
        view.numFilled = 1
        view.isContiguous = False
        view.memType = c_uint32.from_address(surface_ptr + 16).value
        view.surfaceList = params_ptr
        src_rect = _NvRect(top, left, width, height)
        dst_rect = _NvRect(0, 0, width, height)
        transform = _NvTransformParams(1 | 2, 0, 0, pointer(src_rect), pointer(dst_rect))
        surface_lib, transform_lib, _gstreamer = self._nvbuf()
        if transform_lib.NvBufSurfTransform(addressof(view), dst, byref(transform)) != 0:
            return None, None
        if surface_lib.NvBufSurfaceMap(dst, 0, 0, 0) != 0:
            return None, None
        try:
            surface_lib.NvBufSurfaceSyncForCpu(dst, 0, 0)
            base = c_void_p.from_address(dst + 24).value
            if not base:
                return None, None
            addr = c_void_p.from_address(base + 280).value
            pitch = c_uint32.from_address(base + 8).value
            if not addr or pitch < width * 4:
                return None, None
            raw = np.ctypeslib.as_array((c_uint8 * (pitch * height)).from_address(addr))
            crop = np.array(raw.reshape(height, pitch)[:, : width * 4].reshape(height, width, 4), copy=True)
            return crop, [left, top, left + width, top + height]
        finally:
            surface_lib.NvBufSurfaceUnMap(dst, 0, 0)

    def pgie_src_pad_buffer_probe(self, pad, info, u_data):
        self._mark_stage("infer")
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            print("Unable to get GstBuffer")
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            except StopIteration as e:
                print(f"Error in pgie_src_pad_buffer_probe: {e}")
                break
            except Exception as e:
                print(f"Error in pgie_src_pad_buffer_probe: {e}")
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
                continue

            stream_index = int(frame_meta.pad_index)
            self._note_stage_fps("DETECT", stream_index, bool(getattr(frame_meta, "bInferDone", 0)))
            camera = self.camera_by_index.get(stream_index)
            if not camera:
                print(f"Warning: no camera mapping for pad_index={stream_index}")
            try:
                l_frame = l_frame.next
            except StopIteration as e:
                print(f"Error in pgie_src_pad_buffer_probe: {e}")
                break

        return Gst.PadProbeReturn.OK

    def tracker_rgba_src_pad_buffer_probe(self, pad, info, u_data):
        """Capture one coherent frame for each due vehicle API attempt."""
        rgba_started = time.perf_counter() if self._enable_timing_probe else 0.0
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            print("Unable to get GstBuffer")
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            except StopIteration as e:
                print(f"Error in tracker_rgba_src_pad_buffer_probe: {e}")
                break
            except Exception as e:
                print(f"Error in tracker_rgba_src_pad_buffer_probe: {e}")
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
                continue

            stream_index = int(frame_meta.pad_index)
            camera = self.camera_by_index.get(stream_index)

            if not camera:
                print(f"Warning: no camera mapping for pad_index={stream_index}")
            else:
                tracked_dict, frame_width, frame_height = self._extract_objects(
                    frame_meta,
                    require_tracker_id=True,
                )
                detector_dict, _, _ = self._extract_objects(
                    frame_meta,
                    require_tracker_id=True,
                    bbox_source="detector",
                )
                frame_shape = (frame_height, frame_width)
                zone_dict = self._filter_zone_objects(camera, tracked_dict, frame_shape)
                jobs = self.vehicle_event_processor.prepare_frame_jobs(
                    camera,
                    zone_dict,
                    detector_dict=detector_dict,
                    all_tracked_dict=tracked_dict,
                    frame_shape=frame_shape,
                )
                if jobs:
                    frame_surface = self._get_rgba_surface(gst_buffer, frame_meta)
                    try:
                        if frame_surface is not None:
                            full_frame_rgba = None
                            for job in jobs:
                                crop_bbox = list((job.draw_bbox or job.bbox)[:6])
                                crop_bbox = self._scale_bbox_to_surface(
                                    crop_bbox,
                                    frame_shape,
                                    frame_surface.shape,
                                )
                                job.crop_bbox = crop_bbox
                                job.crop_rgba = self._copy_rgba_crop(frame_surface, crop_bbox)
                                if job.needs_full_frame:
                                    if full_frame_rgba is None:
                                        full_frame_rgba = self._copy_rgba_frame(frame_surface)
                                    job.full_frame_rgba = full_frame_rgba
                    finally:
                        if frame_surface is not None:
                            self._unmap_rgba_surface(gst_buffer, frame_meta)

                    self.event_jpeg.submit(jobs)

            try:
                l_frame = l_frame.next
            except StopIteration as e:
                print(f"Error in tracker_rgba_src_pad_buffer_probe: {e}")
                break

        if self._enable_timing_probe:
            self._rgba_ms += (time.perf_counter() - rgba_started) * 1000.0
            self._rgba_n += 1
        return Gst.PadProbeReturn.OK

    def event_demux_src_pad_buffer_probe(self, pad, info, source_id):
        """Hold the demuxed camera frame that matches the plate-read jobs."""
        gst_buffer = info.get_buffer()
        if gst_buffer is None:
            return Gst.PadProbeReturn.OK
        pts = int(gst_buffer.pts) if gst_buffer.pts != Gst.CLOCK_TIME_NONE else -1
        pending = self._pending_snapshot_pts.pop((int(source_id), pts), None)
        if pending is None:
            return Gst.PadProbeReturn.OK
        snapshot_key, hold_refs = pending
        caps = pad.get_current_caps()
        for _ in range(int(hold_refs)):
            self.snapshot_cache.hold(snapshot_key, gst_buffer, caps)
        return Gst.PadProbeReturn.OK

    def tracker_src_pad_buffer_probe(self, pad, info, u_data):
        """Publish latest bbox after tracker without waiting for event work."""
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK
        self._mark_stage("tracker")

        try:
            batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
            l_frame = batch_meta.frame_meta_list
            while l_frame is not None:
                try:
                    frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"Error in tracker_src_pad_buffer_probe: {e}")
                    try:
                        l_frame = l_frame.next
                    except StopIteration:
                        break
                    continue

                stream_index = int(frame_meta.pad_index)
                self._last_frame_times[stream_index] = time.time()
                inferred = bool(getattr(frame_meta, "bInferDone", 0))
                self._note_stage_fps("TRACK", stream_index, inferred)
                if self._enable_timing_probe:
                    self._cam_frames[stream_index] = self._cam_frames.get(stream_index, 0) + 1
                camera = self.camera_by_index.get(stream_index)
                if camera:
                    tracked_dict, frame_width, frame_height = self._extract_objects(
                        frame_meta,
                        require_tracker_id=True,
                        min_confidence=0.1,
                        include_tracked_only=True,
                        stream_index=stream_index,
                    )
                    frame_shape = (frame_height, frame_width)
                    class_filtered = self._filter_objects_by_class(tracked_dict)
                    publish_dict = self._filter_objects_for_camera(camera, tracked_dict, frame_shape)
                    # Shadow and coasting tracks keep their ID internally.
                    # Draw only a box the detector confirmed on this frame.
                    visible_dict = {
                        object_id: bbox
                        for object_id, bbox in publish_dict.items()
                        if len(bbox) < 7 or not bbox[6]
                    }
                    try:
                        if class_filtered and not visible_dict:
                            publish_bboxes(
                                camera,
                                {},
                                frame_shape,
                                hold_if_empty=False,
                            )
                        elif not class_filtered:
                            publish_bboxes(
                                camera,
                                {},
                                frame_shape,
                                hold_if_empty=True,
                            )
                        else:
                            publish_bboxes(
                                camera,
                                visible_dict,
                                frame_shape,
                                hold_if_empty=True,
                            )
                    except Exception as e:
                        print(f"Error publishing tracked bbox: {e}")

                    try:
                        # Liveness must use the same confidence gate that creates
                        # a track state. tracked_dict also carries tracker-only
                        # entries at 0.1 confidence, and refreshing states with
                        # those keeps thousands of dead tracks alive, which makes
                        # the per-frame state scan slow down the pipeline.
                        liveness_dict = {
                            object_id: bbox
                            for object_id, bbox in publish_dict.items()
                            if len(bbox) >= 6
                            and float(bbox[4]) >= float(paramConfig.model.min_confidence)
                        }
                        self.vehicle_event_processor.touch_tracks(
                            camera,
                            liveness_dict,
                            frame_shape=frame_shape,
                        )
                    except Exception as e:
                        print(f"Error touching tracks: {e}")

                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
        except Exception as e:
            print(f"Error in tracker_src_pad_buffer_probe: {e}")

        return Gst.PadProbeReturn.OK

    def cb_newpad(self, decodebin, decoder_src_pad, data):
        source_bin = data

        bin_ghost_pad = source_bin.get_static_pad("src")
        if not bin_ghost_pad:
            print("Failed to get ghost pad\n")
            return

        if bin_ghost_pad.get_target():
            return

        if not bin_ghost_pad.set_target(decoder_src_pad):
            print("Failed to link decoder src pad to source bin ghost pad\n")
            return

    def decodebin_child_added(self, child_proxy, Object, name, user_data):
        if name.find("decodebin") != -1:
            try:
                Object.connect("child-added", self.decodebin_child_added, user_data)
            except TypeError as e:
                print(f"Unable to connect nested decodebin child-added callback: {e}")

        if name.find("nvv4l2decoder") != -1:
            # cudadec-memtype=2 is CUDA unified memory on dGPU. Jetson hardware
            # decode writes NVMM surface-array buffers; unified memtype is invalid there.
            if not self._is_jetson() and Object.find_property("cudadec-memtype") is not None:
                Object.set_property("cudadec-memtype", 2)
            if Object.find_property("enable-max-performance") is not None:
                Object.set_property("enable-max-performance", True)
            # These streams are I/P only. Drop the extra DPB surfaces so a 2K
            # frame is handed downstream as soon as it is decoded.
            if Object.find_property("disable-dpb") is not None:
                Object.set_property("disable-dpb", True)
            if Object.find_property("num-extra-surfaces") is not None:
                Object.set_property("num-extra-surfaces", 0)

        if "source" in name and Object.find_property("drop-on-latency") is not None:
            Object.set_property("drop-on-latency", paramConfig.reconnect.drop_on_latency)
            if Object.find_property("latency") is not None:
                Object.set_property("latency", paramConfig.reconnect.source_latency)
            if os.getenv("DS_RTSP_TCP", "1") == "1" and Object.find_property("protocols") is not None:
                Object.set_property("protocols", 4)

        if name.find("avdec") != -1 and Object.find_property("max-threads") is not None:
            Object.set_property("max-threads", 2)

        # nvurisrcbin inserts two default queues (1s each, not leaky). A short
        # stall fills both, and they stay full because the camera rate matches
        # the output rate. Drop already-decoded frames only. The pre-decode
        # queue must stay intact or a dropped P-frame breaks the GOP.
        if (
            name.find("queue") != -1
            and name.find("dec_que") == -1
            and Object.find_property("leaky") is not None
        ):
            Object.set_property("leaky", 2)
            Object.set_property("max-size-buffers", 1)
            Object.set_property("max-size-bytes", 0)
            Object.set_property("max-size-time", 0)
            print(f"SOURCE_QUEUE leaky name={name}", flush=True)

        if name.find("nvvideoconvert") != -1 or name.find("nvvidconv") != -1:
            if self._is_jetson() and Object.find_property("compute-hw") is not None:
                Object.set_property("compute-hw", 2)

    _NVDEC_CAMERA_LIMIT = 6

    def _use_cpu_decode(self, camera: CameraConfig) -> bool:
        """Keep the first six cameras on NVDEC. Further cameras decode on CPU."""
        cameras = list(self.active_cameras) or list(self.cameras)
        ranked = sorted(cameras, key=lambda item: str(item.code or item.name or item.index or ""))
        if len(ranked) <= self._NVDEC_CAMERA_LIMIT:
            return False
        for order, item in enumerate(ranked):
            if item.index == camera.index:
                return order >= self._NVDEC_CAMERA_LIMIT
        return False

    def _attach_cpu_decoder(self, nbin, convert, pad):
        caps = pad.get_current_caps() or pad.query_caps(None)
        if caps is None or caps.get_size() == 0:
            return
        structure = caps.get_structure(0)
        media = structure.get_name() if structure is not None else ""
        encoding = ""
        if structure is not None and structure.has_field("encoding-name"):
            encoding = structure.get_string("encoding-name") or ""
        encoding = encoding.upper()
        if not media.startswith("application/x-rtp"):
            return
        if encoding in ("H265", "HEVC"):
            depay_name, parse_name, decoder_name = "rtph265depay", "h265parse", "avdec_h265"
        elif encoding in ("H264", ""):
            depay_name, parse_name, decoder_name = "rtph264depay", "h264parse", "avdec_h264"
        else:
            print(f"CPU decode skipped unsupported codec {encoding}\n")
            return

        depay = Gst.ElementFactory.make(depay_name, None)
        parser = Gst.ElementFactory.make(parse_name, None)
        decoder = Gst.ElementFactory.make(decoder_name, None)
        if not depay or not parser or not decoder:
            print(f"Unable to create CPU {encoding or 'H264'} decoder\n")
            return
        if decoder.find_property("max-threads") is not None:
            decoder.set_property("max-threads", 2)
        for element in (depay, parser, decoder):
            nbin.add(element)
            element.sync_state_with_parent()
        if (
            pad.link(depay.get_static_pad("sink")) != Gst.PadLinkReturn.OK
            or not depay.link(parser)
            or not parser.link(decoder)
            or not decoder.link(convert)
        ):
            print("Unable to link CPU decode chain\n")

    def _create_cpu_source_bin(self, index, camera: CameraConfig):
        bin_name = f"source-bin-{camera.id or camera.code or index}"
        nbin = Gst.Bin.new(bin_name)
        if not nbin:
            print("Unable to create source bin\n")
            return None

        rtsp = Gst.ElementFactory.make("rtspsrc", "cpu-rtsp")
        hold = Gst.ElementFactory.make("queue", "cpu-hold")
        upload = Gst.ElementFactory.make("nvvidconv", "cpu-upload")
        upload_caps = Gst.ElementFactory.make("capsfilter", "cpu-upload-caps")
        if not rtsp or not hold or not upload or not upload_caps:
            print(f"Unable to create CPU decode chain for camera {index}\n")
            return None

        rtsp.set_property("location", camera.rtsp)
        rtsp.set_property("latency", paramConfig.reconnect.source_latency)
        rtsp.set_property("drop-on-latency", paramConfig.reconnect.drop_on_latency)
        if os.getenv("DS_RTSP_TCP", "1") == "1" and rtsp.find_property("protocols") is not None:
            rtsp.set_property("protocols", 4)
        hold.set_property("leaky", 2)
        hold.set_property("max-size-buffers", 1)
        hold.set_property("max-size-bytes", 0)
        hold.set_property("max-size-time", 0)
        # Keep this copy on VIC. A CUDA upload from two 2K decoders corrupts
        # the context shared with nvinfer and the tracker.
        if upload.find_property("compute-hw") is not None:
            upload.set_property("compute-hw", 2)
        if upload.find_property("nvbuf-memory-type") is not None:
            upload.set_property("nvbuf-memory-type", self._nvbuf_mem_type())
        if upload.find_property("output-buffers") is not None:
            upload.set_property("output-buffers", 4)
        mux_width = int(paramConfig.streammux.width)
        mux_height = int(paramConfig.streammux.height)
        upload_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                "video/x-raw(memory:NVMM),format=NV12,"
                f"width={mux_width},height={mux_height}"
            ),
        )
        rtsp.connect(
            "pad-added",
            lambda _src, pad, data: self._attach_cpu_decoder(data[0], data[1], pad),
            (nbin, hold),
        )

        Gst.Bin.add(nbin, rtsp)
        Gst.Bin.add(nbin, hold)
        Gst.Bin.add(nbin, upload)
        Gst.Bin.add(nbin, upload_caps)
        if not hold.link(upload) or not upload.link(upload_caps):
            print(f"Unable to link CPU upload chain for camera {index}\n")
            return None

        ghost_pad = Gst.GhostPad.new("src", upload_caps.get_static_pad("src"))
        if not ghost_pad:
            print("Failed to create ghost pad\n")
            return None
        ghost_pad.set_active(True)
        if not nbin.add_pad(ghost_pad):
            print("Failed to add ghost pad to bin\n")
            return None
        return nbin

    def create_source_bin(self, index, camera: CameraConfig):
        label = camera.code or camera.name or str(index)
        if self._use_cpu_decode(camera):
            print(f"SOURCE_DECODE camera={label} mode=cpu", flush=True)
            return self._create_cpu_source_bin(index, camera)
        print(f"SOURCE_DECODE camera={label} mode=nvdec", flush=True)

        bin_name = f"source-bin-{camera.id or camera.code or index}"
        nbin = Gst.Bin.new(bin_name)
        if not nbin:
            print("Unable to create source bin\n")
            return None

        uri_decode_bin = Gst.ElementFactory.make("nvurisrcbin", "uri-decode-bin")
        if not uri_decode_bin:
            print("Unable to create nvurisrcbin\n")
            return None

        uri_decode_bin.set_property("uri", camera.rtsp)
        if uri_decode_bin.find_property("source-id") is not None:
            uri_decode_bin.set_property("source-id", int(index))
        uri_decode_bin.set_property("rtsp-reconnect-interval", paramConfig.reconnect.interval)
        uri_decode_bin.set_property("rtsp-reconnect-attempts", paramConfig.reconnect.attempts)
        uri_decode_bin.set_property("drop-on-latency", paramConfig.reconnect.drop_on_latency)
        if uri_decode_bin.find_property("latency") is not None:
            uri_decode_bin.set_property("latency", paramConfig.reconnect.source_latency)
        # Decode I/IPPP as soon as a picture is ready. Default mode keeps DPB
        # frames, so H.265 overlay boxes sit behind the live video.
        if uri_decode_bin.find_property("low-latency-mode") is not None:
            uri_decode_bin.set_property("low-latency-mode", True)
        # The bin's own converter runs on every 2K frame before our scaler.
        # Allow passthrough when the decoder already produced NVMM, and ask
        # the bin to create the decoder with no extra surfaces.
        if uri_decode_bin.find_property("disable-passthrough") is not None:
            uri_decode_bin.set_property("disable-passthrough", False)
        if uri_decode_bin.find_property("num-extra-surfaces") is not None:
            uri_decode_bin.set_property("num-extra-surfaces", 0)
        if os.getenv("DS_RTSP_TCP", "1") == "1" and uri_decode_bin.find_property("select-rtp-protocol") is not None:
            uri_decode_bin.set_property("select-rtp-protocol", 4)
        if uri_decode_bin.find_property("udp-buffer-size") is not None:
            uri_decode_bin.set_property("udp-buffer-size", 4194304)

        uri_decode_bin.connect(
            "pad-added",
            lambda db, decoder_src_pad, data: self.cb_newpad(db, decoder_src_pad, data),
            nbin,
        )
        try:
            uri_decode_bin.connect("child-added", self.decodebin_child_added, nbin)
        except TypeError as e:
            print(f"Unable to connect decodebin child-added callback: {e}")

        Gst.Bin.add(nbin, uri_decode_bin)

        ghost_pad = Gst.GhostPad.new_no_target("src", Gst.PadDirection.SRC)
        if not ghost_pad:
            print("Failed to create ghost pad\n")
            return None

        ghost_pad.set_active(True)
        if not nbin.add_pad(ghost_pad):
            print("Failed to add ghost pad to bin\n")
            return None

        return nbin

    def _create_and_link_source(self, camera: CameraConfig, sinkpad=None) -> bool:
        self.is_live = True
        source_bin = self.create_source_bin(camera.index, camera)
        if not source_bin:
            print("Unable to create source bin \n")
            return False

        self.pipeline.add(source_bin)
        reuse_pad = sinkpad is not None
        if sinkpad is None:
            padname = f"sink_{camera.index}"
            sinkpad = self.streammux.request_pad_simple(padname)
        if not sinkpad:
            print("Unable to create sink pad bin \n")
            self.pipeline.remove(source_bin)
            return False

        if self._enable_timing_probe and not reuse_pad:
            sinkpad.add_probe(
                Gst.PadProbeType.BUFFER,
                lambda pad, info, u_data, stream_index=camera.index: self.streammux_sink_pad_buffer_probe(
                    pad,
                    info,
                    stream_index,
                ),
                None,
            )
        srcpad = source_bin.get_static_pad("src")
        if not srcpad:
            print("Unable to create src pad bin \n")
            if not reuse_pad:
                self.streammux.release_request_pad(sinkpad)
            self.pipeline.remove(source_bin)
            return False

        scale = Gst.ElementFactory.make("nvvideoconvert", f"source-scale-{camera.index}")
        scale_caps = Gst.ElementFactory.make("capsfilter", f"source-scale-caps-{camera.index}")
        if not scale or not scale_caps:
            print(f"Unable to create source scaler for camera {camera.index}\n")
            if not reuse_pad:
                self.streammux.release_request_pad(sinkpad)
            self.pipeline.remove(source_bin)
            return False
        mux_width = int(paramConfig.streammux.width)
        mux_height = int(paramConfig.streammux.height)
        scale_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                f"video/x-raw(memory:NVMM),width={mux_width},height={mux_height}"
            ),
        )
        # VIC scales and returns the decoded 2K surface before the mux queue.
        if self._is_jetson() and scale.find_property("compute-hw") is not None:
            scale.set_property("compute-hw", 2)
        if scale.find_property("nvbuf-memory-type") is not None:
            scale.set_property("nvbuf-memory-type", self._nvbuf_mem_type())
        if scale.find_property("output-buffers") is not None:
            scale.set_property("output-buffers", 2)

        videorate = None
        rate_filter = None
        if self._process_fps > 0:
            videorate = Gst.ElementFactory.make("videorate", f"source-rate-{camera.index}")
            rate_filter = Gst.ElementFactory.make("capsfilter", f"source-rate-caps-{camera.index}")
            if not videorate or not rate_filter:
                print(f"Unable to create 15 fps normalizer for camera {camera.index}\n")
                if not reuse_pad:
                    self.streammux.release_request_pad(sinkpad)
                self.pipeline.remove(source_bin)
                return False
            fps = Fraction(self._process_fps).limit_denominator(1001)
            rate_filter.set_property(
                "caps",
                Gst.Caps.from_string(
                    f"video/x-raw(memory:NVMM),framerate={fps.numerator}/{fps.denominator}"
                ),
            )
            videorate.set_property("drop-only", True)
            videorate.set_property("max-rate", max(1, int(self._process_fps)))

        # Match the proven backup pipeline: retain only the newest normalized
        # frame before the legacy mux.
        queue = Gst.ElementFactory.make("queue", f"mux-q-{camera.index}")
        if not queue:
            print(f"Unable to create mux queue for camera {camera.index}\n")
            if not reuse_pad:
                self.streammux.release_request_pad(sinkpad)
            self.pipeline.remove(source_bin)
            return False
        queue.set_property("leaky", 2)
        queue.set_property("max-size-buffers", 1)
        queue.set_property("max-size-bytes", 0)
        queue.set_property("max-size-time", 0)
        self.pipeline.add(scale)
        self.pipeline.add(scale_caps)
        if videorate is not None:
            self.pipeline.add(videorate)
            self.pipeline.add(rate_filter)
        self.pipeline.add(queue)
        scale.sync_state_with_parent()
        scale_caps.sync_state_with_parent()
        if videorate is not None:
            videorate.sync_state_with_parent()
            rate_filter.sync_state_with_parent()
        queue.sync_state_with_parent()

        linked = (
            srcpad.link(scale.get_static_pad("sink")) == Gst.PadLinkReturn.OK
            and scale.link(scale_caps)
        )
        if linked and videorate is not None:
            linked = (
                scale_caps.link(videorate)
                and videorate.link(rate_filter)
                and rate_filter.link(queue)
            )
        elif linked:
            linked = scale_caps.link(queue)
        if not linked:
            print(f"Unable to link source scale chain for camera {camera.index}\n")
            for element in (queue, rate_filter, videorate, scale_caps, scale):
                if element is not None:
                    element.set_state(Gst.State.NULL)
                    self.pipeline.remove(element)
            if not reuse_pad:
                self.streammux.release_request_pad(sinkpad)
            self.pipeline.remove(source_bin)
            return False
        if queue.get_static_pad("src").link(sinkpad) != Gst.PadLinkReturn.OK:
            print(f"Unable to link mux queue {camera.index} to streammux\n")
            for element in (queue, rate_filter, videorate, scale_caps, scale):
                if element is not None:
                    element.set_state(Gst.State.NULL)
                    self.pipeline.remove(element)
            if not reuse_pad:
                self.streammux.release_request_pad(sinkpad)
            self.pipeline.remove(source_bin)
            return False

        print(
            f"SOURCE_SCALE camera={camera.code or camera.name or camera.index} "
            f"{mux_width}x{mux_height}",
            flush=True,
        )
        with self._source_lock:
            self._source_bins[camera.index] = source_bin
            self._source_queues[camera.index] = queue
            self._source_scales[camera.index] = scale
            self._source_scale_caps[camera.index] = scale_caps
            if videorate is not None:
                self._source_videorates[camera.index] = videorate
                self._source_rate_filters[camera.index] = rate_filter
            self._streammux_sinkpads[camera.index] = sinkpad

        return True

    def _unlink_and_remove_source(self, camera_index: int, *, release_mux_pad: bool = True):
        with self._source_lock:
            source_bin = self._source_bins.pop(camera_index, None)
            queue = self._source_queues.pop(camera_index, None)
            scale = self._source_scales.pop(camera_index, None)
            scale_caps = self._source_scale_caps.pop(camera_index, None)
            videorate = self._source_videorates.pop(camera_index, None)
            rate_filter = self._source_rate_filters.pop(camera_index, None)
            sinkpad = self._streammux_sinkpads.pop(camera_index, None)

        if source_bin is not None:
            try:
                source_bin.set_state(Gst.State.NULL)
            except Exception as e:
                print(f"Failed to stop source {camera_index}: {e}")

        for element in (videorate, rate_filter, queue, scale_caps, scale):
            if element is not None:
                try:
                    element.set_state(Gst.State.NULL)
                except Exception as e:
                    print(f"Failed to stop source element {camera_index}: {e}")

        if queue is not None:
            try:
                queue_src = queue.get_static_pad("src")
                if queue_src and sinkpad and queue_src.is_linked():
                    queue_src.unlink(sinkpad)
            except Exception as e:
                print(f"Failed to unlink source {camera_index}: {e}")

        if release_mux_pad and sinkpad is not None:
            try:
                self.streammux.release_request_pad(sinkpad)
            except Exception as e:
                print(f"Failed to release streammux pad for source {camera_index}: {e}")
            sinkpad = None

        for element in (queue, rate_filter, videorate, scale_caps, scale):
            if element is not None:
                try:
                    self.pipeline.remove(element)
                except Exception as e:
                    print(f"Failed to remove source element {camera_index}: {e}")

        if source_bin is not None:
            try:
                self.pipeline.remove(source_bin)
            except Exception as e:
                print(f"Failed to remove source {camera_index}: {e}")

        with self._streammux_timing_lock:
            self._streammux_input_times.pop(camera_index, None)
        return sinkpad

    def _reconnect_camera_on_loop(self, camera: CameraConfig, reason: str = ""):
        camera_index = camera.index
        try:
            if self._stop_requested or not self.pipeline or not self.streammux:
                return False
            self._unlink_and_remove_source(camera_index)
            with self._camera_lock:
                now = time.time()
                self._source_start_times[camera_index] = now
                self._last_frame_times.pop(camera_index, None)
            if not self._create_and_link_source(camera):
                print(f"Failed to recreate source for camera {camera_index}")
                return False
            source_bin = self._source_bins.get(camera_index)
            if source_bin is not None:
                source_bin.sync_state_with_parent()
            return False
        finally:
            with self._source_lock:
                self._source_reconnect_pending.discard(camera_index)

    @staticmethod
    def _set_element_prop(element, name, value) -> bool:
        if element is None or element.find_property(name) is None:
            return False
        element.set_property(name, value)
        return True

    def _configure_streammux(self, streammux_batch_size: int) -> None:
        print("STREAMMUX mode=legacy", flush=True)
        if self.is_live:
            self._set_element_prop(self.streammux, "live-source", 1)
        self._set_element_prop(self.streammux, "width", paramConfig.streammux.width)
        self._set_element_prop(self.streammux, "height", paramConfig.streammux.height)
        self._set_element_prop(self.streammux, "sync-inputs", 0)
        self._set_element_prop(self.streammux, "max-latency", 0)
        self._set_element_prop(self.streammux, "batch-size", streammux_batch_size)
        self._set_element_prop(
            self.streammux, "batched-push-timeout", paramConfig.streammux.batched_push_timeout
        )
        self._set_element_prop(self.streammux, "nvbuf-memory-type", self._nvbuf_mem_type())

    def _configure_tracker(self):
        tracker_config_path = "resources/ds/tracker_config.txt"
        config = configparser.ConfigParser()
        config.read(tracker_config_path)
        if "tracker" not in config:
            return
        tracker_config = config["tracker"]
        tracker_dir = os.path.dirname(tracker_config_path)
        int_props = {
            "tracker-width": "tracker-width",
            "tracker-height": "tracker-height",
            "gpu-id": "gpu_id",
        }
        for config_key, prop_name in int_props.items():
            if config_key in tracker_config:
                self.tracker.set_property(prop_name, tracker_config.getint(config_key))
        if "ll-lib-file" in tracker_config:
            self.tracker.set_property("ll-lib-file", tracker_config.get("ll-lib-file"))
        if "ll-config-file" in tracker_config:
            ll_config_file = tracker_config.get("ll-config-file")
            if ll_config_file and not os.path.isabs(ll_config_file):
                ll_config_file = os.path.join(tracker_dir, ll_config_file)
            self.tracker.set_property("ll-config-file", ll_config_file)

    def build_pipeline(self):
        Gst.init(None)

        self.pipeline = Gst.Pipeline()
        self.is_live = False
        with self._camera_lock:
            cameras = list(self.cameras)
        self.active_cameras = [c for c in cameras if self._is_valid_uri(c.rtsp)]
        self.number_sources = len(self.active_cameras)
        with self._camera_lock:
            self.camera_by_index = {camera.index: camera for camera in self.active_cameras}
            now = time.time()
            self._source_start_times = {camera.index: now for camera in self.active_cameras}
            self._last_frame_times = {}
        with self._streammux_timing_lock:
            self._streammux_input_times = {}
            self._mux_input_seen = set()
            self._streammux_batch_stats = self._new_streammux_batch_stats()
        if self.number_sources == 0:
            print("No valid RTSP sources. Pipeline will not start.")
            return False
        self._print_active_cameras()

        if not self.pipeline:
            print(" Unable to create Pipeline \n")

        self.streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
        if not self.streammux:
            print(" Unable to create NvStreamMux \n")
            return False

        self.pipeline.add(self.streammux)
        if self._process_fps > 0:
            print(
                f"PROCESS_FPS normalize={self._process_fps:g} "
                "videorate after decode",
                flush=True,
            )
        for camera in self.active_cameras:
            self._create_and_link_source(camera)

        self.pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
        if not self.pgie:
            print(" Unable to create pgie \n")
            return False

        self.tracker = Gst.ElementFactory.make("nvtracker", "tracker")
        if not self.tracker:
            print(" Unable to create tracker \n")
            return False

        self.tracker_tee = Gst.ElementFactory.make("tee", "tracker-tee")
        if not self.tracker_tee:
            print(" Unable to create tracker tee \n")
            return False

        caps1 = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA")

        self.event_queue = Gst.ElementFactory.make("queue", "event-queue")
        if not self.event_queue:
            print(" Unable to create event queue \n")
            return False
        # Keep the tracker thread free. The capture probe creates the job and
        # copies its frame in the same pass, so a dropped frame only delays the
        # attempt to the next frame. A blocking queue here would stall bbox too.
        # DS_EVENT_QUEUE_STRICT=1 restores the previous blocking behaviour.
        strict_handoff = os.getenv("DS_EVENT_QUEUE_STRICT", "0") == "1"
        self.event_queue.set_property("leaky", 0 if strict_handoff else 2)
        self.event_queue.set_property("max-size-buffers", 2 if strict_handoff else 1)
        self.event_queue.set_property("max-size-bytes", 0)
        self.event_queue.set_property("max-size-time", 0)

        self.event_nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "event-convertor")
        if not self.event_nvvidconv:
            print(" Unable to create event nvvidconv \n")
            return False

        self.event_filter = Gst.ElementFactory.make("capsfilter", "event-filter")
        if not self.event_filter:
            print(" Unable to create event filter \n")
            return False
        self.event_filter.set_property("caps", caps1)

        self.event_sink = Gst.ElementFactory.make("fakesink", "event-fakesink")
        if not self.event_sink:
            print(" Unable to create event fakesink \n")
            return False
        self.event_sink.set_property("sync", 0)
        self.event_sink.set_property("async", 0)

        streammux_batch_size = max(1, int(self.number_sources))
        self._configure_streammux(streammux_batch_size)
        self.pgie.set_property('config-file-path', paramConfig.streammux.config_file_path)
        if self.tracker:
            self._configure_tracker()
        pgie_batch_size = int(self.pgie.get_property("batch-size"))
        if streammux_batch_size > pgie_batch_size:
            print(
                f"Unable to start: {streammux_batch_size} cameras exceed "
                f"pgie batch-size {pgie_batch_size}"
            )
            return False

        mem_type = self._nvbuf_mem_type()
        if self.event_nvvidconv is not None:
            self.event_nvvidconv.set_property("nvbuf-memory-type", mem_type)

        self.live_queue = Gst.ElementFactory.make("queue", "live-queue")
        self.live_sink = Gst.ElementFactory.make("fakesink", "live-sink")
        if not self.live_queue or not self.live_sink:
            print(" Unable to create live tracker branch \n")
            return False
        self.live_queue.set_property("leaky", 2)
        self.live_queue.set_property("max-size-buffers", 2)
        self.live_queue.set_property("max-size-bytes", 0)
        self.live_queue.set_property("max-size-time", 0)
        self.live_sink.set_property("sync", 0)
        self.live_sink.set_property("async", 0)

        self.pipeline.add(self.pgie)
        self.pipeline.add(self.tracker)
        self.pipeline.add(self.tracker_tee)
        self.pipeline.add(self.live_queue)
        self.pipeline.add(self.live_sink)
        if self.event_queue is not None:
            self.pipeline.add(self.event_queue)
            self.pipeline.add(self.event_nvvidconv)
            self.pipeline.add(self.event_filter)
            self.pipeline.add(self.event_sink)

        if not self.streammux.link(self.pgie):
            print("Failed to link streammux to pgie")
            return False
        if not self.pgie.link(self.tracker):
            print("Failed to link pgie to tracker")
            return False
        if not self.tracker.link(self.tracker_tee):
            print("Failed to link tracker to tracker tee")
            return False
        tee_pad_live = self.tracker_tee.request_pad(self.tracker_tee.get_pad_template("src_%u"), None, None)
        if tee_pad_live is None:
            print("Failed to request tracker tee live pad")
            return False
        if tee_pad_live.link(self.live_queue.get_static_pad("sink")) != Gst.PadLinkReturn.OK:
            print("Failed to link tracker tee to live queue")
            return False
        if not self.live_queue.link(self.live_sink):
            print("Failed to link live queue to live sink")
            return False
        if self.event_queue is not None:
            tee_pad_event = self.tracker_tee.request_pad(self.tracker_tee.get_pad_template("src_%u"), None, None)
            if tee_pad_event is None:
                print("Failed to request tracker tee event pad")
                return False
            if tee_pad_event.link(self.event_queue.get_static_pad("sink")) != Gst.PadLinkReturn.OK:
                print("Failed to link tracker tee to event queue")
                return False
        if self.event_queue is not None:
            if not self.event_queue.link(self.event_nvvidconv):
                print("Failed to link event queue to event nvvidconv")
                return False
            if not self.event_nvvidconv.link(self.event_filter):
                print("Failed to link event nvvidconv to event filter")
                return False
            if not self.event_filter.link(self.event_sink):
                print("Failed to link event filter to event sink")
                return False
        return True

    def run(self):
        self._stop_requested = False
        with self._fatal_lock:
            self._pipeline_fatal_reason = None
        if self.build_pipeline() is False:
            self._mark_fatal_error("pipeline build failed")
            return
        self.vehicle_event_processor.start()
        self.event_jpeg.start()
        loop = GLib.MainLoop()
        self._loop = loop
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.bus_call, loop)

        # Probe 0: streammux src pad - log batch gom duoc va thoi gian gom.
        if self._enable_timing_probe:
            streammux_src_pad = self.streammux.get_static_pad("src")
            if not streammux_src_pad:
                print(" Unable to get streammux src pad \n")
            else:
                streammux_src_pad.add_probe(
                    Gst.PadProbeType.BUFFER,
                    lambda pad, info, u_data: self.streammux_src_pad_buffer_probe(pad, info, u_data),
                    None,
                )

        pgie_src_pad = self.pgie.get_static_pad("src")
        if not pgie_src_pad:
            print(" Unable to get pgie src pad \n")
        else:
            pgie_src_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                lambda pad, info, u_data: self.pgie_src_pad_buffer_probe(pad, info, u_data),
                None,
            )

        tracker_src_pad = self.tracker.get_static_pad("src")
        if not tracker_src_pad:
            print(" Unable to get tracker src pad \n")
        else:
            tracker_src_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                lambda pad, info, u_data: self.tracker_src_pad_buffer_probe(pad, info, u_data),
                None,
            )

        rgba_src_pad = self.event_filter.get_static_pad("src") if self.event_filter is not None else None
        if not rgba_src_pad:
            print(" Unable to get event RGBA src pad \n")
        else:
            rgba_src_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                lambda pad, info, u_data: self.tracker_rgba_src_pad_buffer_probe(pad, info, u_data),
                None,
            )

        try:
            self.pipeline.set_state(Gst.State.PLAYING)
            loop.run()
        except Exception as e:
            self._mark_fatal_error(f"pipeline exception: {e}")
            print(f"Error in main: {e}")
        finally:
            if not self._stop_requested and self.get_fatal_exit_reason() is None:
                self._mark_fatal_error("pipeline loop exited unexpectedly")
        try:
            self.pipeline.set_state(Gst.State.NULL)
        except Exception:
            pass
        self.event_jpeg.stop()
        self.vehicle_event_processor.stop()
        self.snapshot_cache.stop()
        self._destroy_crop_surface()
        self._loop = None
