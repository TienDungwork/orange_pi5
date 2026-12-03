from __future__ import annotations

import json
import hashlib
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import paho.mqtt.client as mqtt

from ..helpers.event_log import log_published_event
from ..helpers.log import tlog
from ..models.mqtt_config import mqttConfig, mqtt_client_id

_client_lock = threading.Lock()
_client: Optional[mqtt.Client] = None
_connected = False


@dataclass(slots=True)
class VehicleEventJob:
    body: dict
    camera_name: str = ""
    object_id: str = ""
    attempts: int = 0
    spool_path: Optional[str] = None


_SPOOL_DIR = Path("data") / "event_spool"
_spool_lock = threading.Lock()


def _safe_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("._") or "event"


def _persist_job(job: VehicleEventJob, max_files: int) -> Optional[str]:
    try:
        with _spool_lock:
            _SPOOL_DIR.mkdir(parents=True, exist_ok=True)
            existing = sorted(
                (path for path in _SPOOL_DIR.glob("*.json") if path.is_file()),
                key=lambda path: path.stat().st_mtime,
            )
            while len(existing) >= max(1, int(max_files)):
                oldest = existing.pop(0)
                oldest.unlink(missing_ok=True)
            encoded = json.dumps(job.body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()[:16]
            filename = (
                f"{_safe_part(job.camera_name)}_"
                f"{_safe_part(job.object_id)}_{digest}.json"
            )
            path = _SPOOL_DIR / filename
            temp_path = path.with_suffix(".tmp")
            temp_path.write_text(
                json.dumps(
                    {
                        "body": job.body,
                        "camera_name": job.camera_name,
                        "object_id": job.object_id,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            temp_path.replace(path)
        return str(path)
    except Exception as exc:
        tlog("zone_flow", f"Vehicle event spool write error={exc}")
        return None


def _remove_spooled_job(job: VehicleEventJob) -> None:
    if not job.spool_path:
        return
    try:
        Path(job.spool_path).unlink(missing_ok=True)
    except Exception as exc:
        tlog("zone_flow", f"Vehicle event spool remove error={exc}")


def _on_connect(client, userdata, flags, rc):
    global _connected
    _connected = rc == 0
    tlog("zone_flow", f"Vehicle event MQTT connect rc={rc}")


def _on_disconnect(client, userdata, rc):
    global _connected
    _connected = False
    tlog("zone_flow", f"Vehicle event MQTT disconnect rc={rc}")


def _event_topic() -> str:
    topic = getattr(mqttConfig, "zone_flow_events_topic", "") or ""
    if topic:
        return topic
    return f"smart_vms/ai_events/{mqttConfig.ai_module}"


def _get_client() -> Optional[mqtt.Client]:
    global _client, _connected
    with _client_lock:
        if _client is not None and _connected:
            return _client
        if _client is not None:
            try:
                _client.loop_stop()
                _client.disconnect()
            except Exception:
                pass
            _client = None
            _connected = False
        try:
            c = mqtt.Client(
                client_id=mqtt_client_id("vehicle_event"),
                clean_session=True,
            )
            c.on_connect = _on_connect
            c.on_disconnect = _on_disconnect
            c.reconnect_delay_set(min_delay=1, max_delay=5)
            if hasattr(c, "max_queued_messages_set"):
                c.max_queued_messages_set(128)
            if hasattr(c, "max_inflight_messages_set"):
                c.max_inflight_messages_set(20)
            if mqttConfig.username:
                c.username_pw_set(mqttConfig.username, mqttConfig.password)
            c.connect(mqttConfig.broker, mqttConfig.port, 60)
            c.loop_start()
            deadline = time.time() + 3.0
            while not _connected and time.time() < deadline:
                time.sleep(0.05)
            if not _connected:
                tlog("zone_flow", f"Vehicle event MQTT not connected broker={mqttConfig.broker}:{mqttConfig.port}")
                return None
            _client = c
            return c
        except Exception as e:
            tlog("zone_flow", f"Vehicle event MQTT connect error={e}")
            return None


def _close_client() -> None:
    global _client, _connected
    with _client_lock:
        if _client is not None:
            try:
                _client.loop_stop()
                _client.disconnect()
            except Exception:
                pass
        _client = None
        _connected = False


class VehicleEventPublisher:
    def __init__(self, max_queue_size: int = 128):
        # A stalled broker must not keep every JPEG in RAM or on disk.
        self._max_queue_size = max(1, int(max_queue_size))
        self._queue: queue.Queue[VehicleEventJob] = queue.Queue(maxsize=self._max_queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._load_spooled_jobs()
        self._thread = threading.Thread(
            target=self._run,
            name="vehicle-event-publisher",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(timeout, 0.1))
        self._thread = None
        _close_client()

    def enqueue(self, body: dict, camera_name: str = "", object_id: str = "") -> bool:
        camera_label = camera_name or str(body.get("camera_id") or "unknown")
        object_label = object_id or str(body.get("entity_id") or "unknown")
        if self._stop_event.is_set():
            print(f"VEHICLE_EVENT skipped camera={camera_label} object={object_label} reason=publisher_stopped")
            return False
        if self._thread is None or not self._thread.is_alive():
            self.start()
        job = VehicleEventJob(
            body=body,
            camera_name=camera_label,
            object_id=object_label,
        )
        if not self._remember(job):
            print(
                f"VEHICLE_EVENT dropped camera={camera_label} "
                f"object={object_label} reason=queue_full"
            )
            return False
        tlog("zone_flow", f"Vehicle event queued camera_id={body.get('camera_id')} object={body.get('entity_id')}")
        return True

    def _remember(self, job: VehicleEventJob) -> bool:
        """Keep one copy, in RAM if the queue has room, otherwise on a capped spool."""
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            job.spool_path = _persist_job(job, self._max_queue_size)
            return job.spool_path is not None

    def _load_spooled_jobs(self) -> None:
        try:
            paths = list(_SPOOL_DIR.glob("*.json"))
        except OSError:
            return
        with self._queue.mutex:
            queued_paths = {
                str(item.spool_path)
                for item in list(self._queue.queue)
                if item.spool_path
            }
        for path in paths:
            if str(path) in queued_paths:
                continue
            if self._queue.full():
                break
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                body = saved.get("body")
                if not isinstance(body, dict):
                    continue
                self._queue.put_nowait(
                    VehicleEventJob(
                        body=body,
                        camera_name=str(saved.get("camera_name") or ""),
                        object_id=str(saved.get("object_id") or ""),
                        spool_path=str(path),
                    )
                )
            except queue.Full:
                break
            except Exception as exc:
                tlog("zone_flow", f"Vehicle event spool load error path={path} error={exc}")

    def _run(self) -> None:
        _get_client()
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                self._load_spooled_jobs()
                continue
            try:
                if self._publish(job):
                    _remove_spooled_job(job)
                else:
                    if self._stop_event.is_set():
                        print(
                            f"VEHICLE_EVENT skipped camera={job.camera_name} "
                            f"object={job.object_id} reason=publisher_stopping"
                        )
                    else:
                        job.attempts += 1
                        tlog(
                            "zone_flow",
                            f"Vehicle event retry camera={job.camera_name} "
                            f"object={job.object_id} attempt={job.attempts}",
                        )
                        time.sleep(min(5.0, 0.5 * job.attempts))
                        if not self._remember(job):
                            print(
                                f"VEHICLE_EVENT dropped camera={job.camera_name} "
                                f"object={job.object_id} reason=queue_full"
                            )
            finally:
                self._queue.task_done()

    def _publish(self, job: VehicleEventJob) -> bool:
        topic = _event_topic()
        body = job.body
        payload = json.dumps(body, ensure_ascii=False)
        for attempt in range(1, 4):
            client = _get_client()
            if client is None:
                time.sleep(0.2)
                continue
            try:
                info = client.publish(topic, payload, qos=1)
                info.wait_for_publish(timeout=2.0)
                if info.rc == mqtt.MQTT_ERR_SUCCESS:
                    print(f"VEHICLE_EVENT sent camera={job.camera_name} object={job.object_id}")
                    tlog("zone_flow", f"Vehicle event published topic={topic} camera_id={body.get('camera_id')} object={body.get('entity_id')}")
                    log_published_event(topic=topic, body=body)
                    return True
                tlog("zone_flow", f"Vehicle event publish rc={info.rc} attempt={attempt} topic={topic}")
            except Exception as e:
                tlog("zone_flow", f"Vehicle event publish error={e} attempt={attempt} topic={topic}")
            time.sleep(0.2)
        return False
