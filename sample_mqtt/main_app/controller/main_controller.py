from __future__ import annotations

from PyQt5 import QtCore
from typing import Dict, List, Optional
import threading
import time

from .ds_controller import DeepStreamPipeline
from ..models import CameraConfig
from ..models.param_config import paramConfig
from ..services.mqtt_bbox import clear_bboxes_for_cameras, start_bbox_publisher, stop_bbox_publisher
from ..services.mqtt_cameras import load_cameras_from_mqtt
from ..threads import ThreadMqttCamerasWatcher, ThreadMqttPolygonsWatcher


class MainController(QtCore.QObject):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cameras_config: List[CameraConfig] = []
        self._config_lock = threading.RLock()
        self._camera_configs_by_key: Dict[str, CameraConfig] = {}
        self._zones_by_key: Dict[str, List[dict]] = {}

        self.polygon_watcher: Optional[ThreadMqttPolygonsWatcher] = None
        self.camera_watcher: Optional[ThreadMqttCamerasWatcher] = None
        self.ds_controller: Optional[DeepStreamPipeline] = None
        self._pipeline_thread: Optional[threading.Thread] = None
        self._health_thread: Optional[threading.Thread] = None
        self._health_active = False
        self._last_health_restart_ts = 0.0
        self._last_fatal_restart_ts = 0.0

        self.set_config_from_mqtt()
        with self._config_lock:
            self._remember_zones_from_cameras_locked(self.cameras_config)
            self._rebuild_camera_key_map_locked()

        self.polygon_watcher = ThreadMqttPolygonsWatcher(
            camera_configs_by_key=self._camera_configs_by_key,
            zones_by_key=self._zones_by_key,
            lock=self._config_lock,
        )
        self.polygon_watcher.polygons_updated.connect(self.apply_polygon_update)
        self.camera_watcher = ThreadMqttCamerasWatcher()
        self.camera_watcher.cameras_updated.connect(self.apply_camera_snapshot)

    @staticmethod
    def _camera_keys(cam: CameraConfig) -> List[str]:
        keys: List[str] = []
        for key in (cam.code, cam.id, cam.name):
            if key is None:
                continue
            value = str(key).strip()
            if value and value not in keys:
                keys.append(value)
        return keys

    @staticmethod
    def _set_camera_zones(cam: CameraConfig, zones: Optional[List[dict]]) -> None:
        zones = zones or []
        cam.zones = zones
        cam.polygon = zones[0]["polygon"] if zones else None
        cam.zone_id = zones[0].get("zone_id") if zones else None
        cam.zone_name = zones[0].get("zone_name") if zones else None

    def _remember_zones_from_cameras_locked(self, cameras: List[CameraConfig]) -> None:
        for cam in cameras:
            zones = getattr(cam, "zones", None)
            if zones is None:
                continue
            for key in self._camera_keys(cam):
                self._zones_by_key[key] = zones

    def _rebuild_camera_key_map_locked(self) -> None:
        self._camera_configs_by_key.clear()
        for cam in self.cameras_config:
            for key in self._camera_keys(cam):
                self._camera_configs_by_key[key] = cam

    def _attach_known_zones_locked(self, cameras: List[CameraConfig]) -> None:
        old_by_key = dict(self._camera_configs_by_key)
        for cam in cameras:
            zones_found = False
            zones: Optional[List[dict]] = None
            for key in self._camera_keys(cam):
                if key in self._zones_by_key:
                    zones = self._zones_by_key[key]
                    zones_found = True
                    break
            if not zones_found:
                for key in self._camera_keys(cam):
                    old_cam = old_by_key.get(key)
                    if old_cam is not None and getattr(old_cam, "zones", None) is not None:
                        zones = old_cam.zones
                        zones_found = True
                        break
            if zones_found:
                self._set_camera_zones(cam, zones)

    @staticmethod
    def _runtime_signature(cameras: List[CameraConfig]) -> tuple:
        return tuple(
            (cam.index, str(cam.id or ""), str(cam.code or ""), str(cam.rtsp or ""))
            for cam in cameras
        )

    @staticmethod
    def _valid_camera_rows(cameras: List[CameraConfig]) -> tuple:
        rows = []
        for cam in cameras:
            rtsp = str(cam.rtsp or "")
            if not (rtsp.startswith("rtsp://") or rtsp.startswith("rtmp://")):
                continue
            key = str(cam.id or cam.code or cam.name or cam.index)
            name = str(cam.name or cam.code or cam.id or cam.index)
            rows.append((key, int(cam.index or 0), name, rtsp))
        return tuple(rows)

    def _print_camera_usage_change(self, old_cameras: List[CameraConfig], new_cameras: List[CameraConfig]) -> None:
        old_rows = self._valid_camera_rows(old_cameras)
        new_rows = self._valid_camera_rows(new_cameras)
        if old_rows == new_rows:
            return
        old_map = {row[0]: row for row in old_rows}
        new_map = {row[0]: row for row in new_rows}
        added = [row for key, row in new_map.items() if key not in old_map]
        removed = [row for key, row in old_map.items() if key not in new_map]
        changed = [new_map[key] for key in new_map.keys() & old_map.keys() if new_map[key][1:] != old_map[key][1:]]
        print(
            f"CAMERA_USAGE_CHANGED old_count={len(old_rows)} new_count={len(new_rows)} "
            f"added={len(added)} removed={len(removed)} changed={len(changed)}"
        )
        print(f"VALID_CAMERAS count={len(new_rows)}")
        for _, _, name, rtsp in new_rows:
            print(f"VALID_CAMERA name={name} rtsp={rtsp}")

    @staticmethod
    def _camera_codes(cameras: List[CameraConfig]) -> set[str]:
        return {str(cam.code).strip() for cam in cameras if cam.code}

    def set_config_from_mqtt(self):
        cameras = load_cameras_from_mqtt()
        if not cameras:
            return
        self.cameras_config = cameras

    def _start_ds_locked(self) -> None:
        if not self.cameras_config:
            return
        if self._pipeline_thread and self._pipeline_thread.is_alive():
            return

        self.ds_controller = DeepStreamPipeline(list(self.cameras_config))
        self._pipeline_thread = threading.Thread(
            target=self.ds_controller.run,
            name="deepstream-pipeline",
            daemon=True,
        )
        self._pipeline_thread.start()

    def _stop_ds_locked(self) -> None:
        controller = self.ds_controller
        thread = self._pipeline_thread
        if controller:
            controller.stop()
        if thread and thread.is_alive():
            thread.join(timeout=10.0)
        self.ds_controller = None
        self._pipeline_thread = None

    def _restart_ds_locked(self, reason: str) -> None:
        print(f"PIPELINE_RESTART reason={reason}")
        self._stop_ds_locked()
        self._start_ds_locked()

    def _maybe_restart_after_fatal_error_locked(self, reason: str, cooldown_seconds: float) -> None:
        now = time.time()
        if now - self._last_fatal_restart_ts < cooldown_seconds:
            remaining = cooldown_seconds - (now - self._last_fatal_restart_ts)
            print(
                f"PIPELINE_FATAL_RESTART_DEFERRED reason={reason} "
                f"cooldown_remaining={remaining:.0f}s"
            )
            return
        self._last_fatal_restart_ts = now
        self._restart_ds_locked(reason)

    @QtCore.pyqtSlot(object)
    def apply_camera_snapshot(self, cameras_obj) -> None:
        cameras = list(cameras_obj or [])
        with self._config_lock:
            self._attach_known_zones_locked(cameras)
            self._print_camera_usage_change(self.cameras_config, cameras)
            old_signature = self._runtime_signature(self.cameras_config)
            new_signature = self._runtime_signature(cameras)
            removed_codes = self._camera_codes(self.cameras_config) - self._camera_codes(cameras)
            if removed_codes:
                clear_bboxes_for_cameras(removed_codes)

            self.cameras_config = cameras
            self._remember_zones_from_cameras_locked(self.cameras_config)
            self._rebuild_camera_key_map_locked()

            if not cameras:
                self._stop_ds_locked()
                return

            if self.ds_controller is None or not (self._pipeline_thread and self._pipeline_thread.is_alive()):
                self._start_ds_locked()
            elif old_signature != new_signature:
                self._restart_ds_locked("camera source list changed")
            else:
                self.ds_controller.update_cameras(list(self.cameras_config))

    @QtCore.pyqtSlot(str)
    def apply_polygon_update(self, camera_code: str) -> None:
        with self._config_lock:
            if self.ds_controller is None:
                return
            self.ds_controller.update_cameras(list(self.cameras_config))

    def _start_health_watcher(self) -> None:
        if self._health_thread and self._health_thread.is_alive():
            return
        self._health_active = True
        self._health_thread = threading.Thread(
            target=self._health_loop,
            name="deepstream-health-watch",
            daemon=True,
        )
        self._health_thread.start()

    def _health_loop(self) -> None:
        stall_timeout = max(30.0, float(paramConfig.reconnect.interval) * 6.0)
        poll_interval = max(2.0, min(10.0, float(paramConfig.reconnect.interval)))
        fatal_restart_cooldown = max(60.0, stall_timeout)
        while self._health_active:
            time.sleep(poll_interval)
            with self._config_lock:
                if not self.cameras_config:
                    continue

                thread = self._pipeline_thread
                controller = self.ds_controller

                if thread is not None and not thread.is_alive() and controller is not None:
                    reason = controller.get_fatal_exit_reason()
                    if reason:
                        self._maybe_restart_after_fatal_error_locked(
                            f"fatal error: {reason}",
                            fatal_restart_cooldown,
                        )
                    continue

                if controller is None or thread is None or not thread.is_alive():
                    continue

                # A camera that misses batches is still linked. Unlinking it
                # removes bbox until a full source rebuild, which is the dropout.

    def start_pipeline(self):
        start_bbox_publisher()
        if self.polygon_watcher:
            self.polygon_watcher.start()
        if self.camera_watcher:
            self.camera_watcher.start()
        with self._config_lock:
            self._start_ds_locked()
        self._start_health_watcher()

    def stop_pipeline(self):
        self._health_active = False
        if self.camera_watcher:
            self.camera_watcher.stop()
            self.camera_watcher.wait(2000)
        if self.polygon_watcher:
            self.polygon_watcher.stop()
            self.polygon_watcher.wait(2000)
        with self._config_lock:
            self._stop_ds_locked()
        if self._health_thread and self._health_thread.is_alive():
            self._health_thread.join(timeout=2.0)
        stop_bbox_publisher()
