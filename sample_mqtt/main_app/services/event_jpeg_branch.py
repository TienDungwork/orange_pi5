from __future__ import annotations

import queue
import threading
import time
from typing import Callable

from ..models.vehicle_api_config import vehicleAPIConfig
from .image_payloads import annotate_bbox, encode_jpeg_under_limit, rgba_to_bgr
from .vehicle_event_processor import VehicleAPIJob


class EventJpegBranch:
    """Encode event images off the tracker thread.

    The queue is bounded on purpose: a saturated encoder must never grow the
    process without limit. A dropped job is handed back to the processor so the
    track keeps its plate attempt and retries on a later frame.
    """

    def __init__(
        self,
        submit_jobs: Callable[[list[VehicleAPIJob]], None],
        on_drop: Callable[[VehicleAPIJob], None] | None = None,
        maxsize: int = 32,
        workers: int = 1,
    ):
        self._submit_jobs = submit_jobs
        self._on_drop = on_drop
        self._queue: queue.Queue[VehicleAPIJob] = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._thread_lock = threading.Lock()
        self._workers = max(1, int(workers))
        self._dropped = 0
        self._encoded = 0

    def start(self) -> None:
        with self._thread_lock:
            if self._threads and any(thread.is_alive() for thread in self._threads):
                return
            self._stop.clear()
            self._threads = [
                threading.Thread(
                    target=self._run,
                    name=f"event-jpeg-{index}",
                    daemon=True,
                )
                for index in range(self._workers)
            ]
            for thread in self._threads:
                thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        self._stop.set()
        with self._thread_lock:
            threads = list(self._threads)
            self._threads = []
        deadline = time.monotonic() + max(timeout, 0.1)
        for thread in threads:
            thread.join(timeout=max(0.1, deadline - time.monotonic()))

    def _is_running(self) -> bool:
        with self._thread_lock:
            return any(thread.is_alive() for thread in self._threads)

    def submit(self, jobs: list[VehicleAPIJob]) -> None:
        if not jobs:
            return
        if not self._is_running():
            self.start()
        for job in jobs:
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                # Never block the capture thread: hand the job back so the
                # processor releases in_flight and refunds the attempt.
                self._dropped += 1
                print(
                    f"EVENT_JPEG dropped camera={job.camera_name} "
                    f"object={job.object_id} reason=backpressure"
                )
                if self._on_drop is not None:
                    self._on_drop(job)

    def stats(self) -> dict:
        return {
            "queued": self._queue.qsize(),
            "dropped": self._dropped,
            "encoded": self._encoded,
            "workers": self._workers,
            "active": sum(1 for thread in self._threads if thread.is_alive()),
        }

    def _run(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._encode(job)
                self._encoded += 1
                self._submit_jobs([job])
            except Exception as exc:
                print(
                    f"EVENT_JPEG failed camera={job.camera_name} "
                    f"object={job.object_id} error={exc}"
                )
                self._submit_jobs([job])
            finally:
                self._queue.task_done()

    def _encode(self, job: VehicleAPIJob) -> None:
        crop_bgr = rgba_to_bgr(job.crop_rgba)
        if crop_bgr is not None:
            job.crop_bgr = crop_bgr
            job.crop_rgba = None

        if not job.needs_full_frame or job.full_frame_rgba is None:
            job.full_frame_rgba = None
            return
        frame_bgr = rgba_to_bgr(job.full_frame_rgba)
        if frame_bgr is None:
            return
        encoded = encode_jpeg_under_limit(
            annotate_bbox(frame_bgr, job.crop_bbox or job.draw_bbox or job.bbox),
            max_bytes=vehicleAPIConfig.max_image_bytes,
            quality=vehicleAPIConfig.jpeg_quality,
        )
        if encoded:
            job.snapshot_jpeg = encoded
            job.full_frame_rgba = None
