from __future__ import annotations

import threading
from typing import Optional

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst


class FrameSnapshotCache:
    """Hold one NVMM frame per (source_id, frame_num) and JPEG-encode it once.

    The entry count is capped. A missed release drops the oldest frame instead
    of retaining every NVMM surface.
    """

    _MAX_ENTRIES = 48

    def __init__(self, width: int = 1920, height: int = 1080, quality: int = 90):
        self._width = int(width)
        self._height = int(height)
        self._quality = int(quality)
        self._lock = threading.RLock()
        self._encode_lock = threading.Lock()
        self._entries: dict[tuple[int, int], dict] = {}
        self._pipeline = None
        self._appsrc = None
        self._appsink = None

    def start(self) -> bool:
        with self._lock:
            if self._pipeline is not None:
                return True
            desc = (
                "appsrc name=asrc format=3 is-live=false block=false max-buffers=2 "
                "! nvvideoconvert "
                f"! video/x-raw(memory:NVMM),format=NV12,width={self._width},height={self._height} "
                f"! nvjpegenc quality={self._quality} "
                "! appsink name=jsink sync=false max-buffers=2 drop=false"
            )
            pipeline = Gst.parse_launch(desc)
            if pipeline is None:
                print("Unable to create snapshot encode pipeline")
                return False
            if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                print("Unable to start snapshot encode pipeline")
                pipeline.set_state(Gst.State.NULL)
                return False
            self._pipeline = pipeline
            self._appsrc = pipeline.get_by_name("asrc")
            self._appsink = pipeline.get_by_name("jsink")
            return True

    def stop(self) -> None:
        with self._lock:
            self._entries.clear()
            pipeline = self._pipeline
            self._pipeline = None
            self._appsrc = None
            self._appsink = None
        if pipeline is not None:
            try:
                pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass

    def hold(self, key: tuple[int, int], gst_buffer, caps=None) -> None:
        if not key or gst_buffer is None:
            return
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._entries[key] = {"buffer": gst_buffer, "caps": caps, "jpeg": None, "refs": 1}
            else:
                entry["refs"] = int(entry.get("refs", 0)) + 1
                if entry.get("buffer") is None and entry.get("jpeg") is None:
                    entry["buffer"] = gst_buffer
                    entry["caps"] = caps or entry.get("caps")
            while len(self._entries) > self._MAX_ENTRIES:
                oldest = next(iter(self._entries))
                self._entries.pop(oldest, None)
                print(f"SNAPSHOT_CACHE dropped key={oldest} reason=cap", flush=True)

    def encode(self, key: Optional[tuple[int, int]]) -> Optional[bytes]:
        if not key:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            cached = entry.get("jpeg")
            if cached:
                return cached
            buffer = entry.get("buffer")
            caps = entry.get("caps")
        jpeg = self._encode_buffer(buffer, caps)
        if not jpeg:
            return None
        with self._lock:
            current = self._entries.get(key)
            if current is None:
                return jpeg
            if current.get("jpeg") is None:
                current["jpeg"] = jpeg
                current["buffer"] = None
            return current.get("jpeg") or jpeg

    def release(self, key: Optional[tuple[int, int]]) -> None:
        if not key:
            return
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry["refs"] = int(entry.get("refs", 1)) - 1
            if entry["refs"] <= 0:
                self._entries.pop(key, None)

    def _encode_buffer(self, gst_buffer, caps=None) -> Optional[bytes]:
        if gst_buffer is None or self._appsrc is None or self._appsink is None:
            return None
        with self._encode_lock:
            try:
                if caps is not None:
                    sample_in = Gst.Sample.new(gst_buffer, caps, None, None)
                    result = self._appsrc.emit("push-sample", sample_in)
                else:
                    result = self._appsrc.emit("push-buffer", gst_buffer)
                if int(result) != int(Gst.FlowReturn.OK):
                    print(f"EVENT_JPEG_PUSH flow={int(result)}")
                    return None
                sample = self._appsink.emit("try-pull-sample", Gst.SECOND)
                if sample is None:
                    print("EVENT_JPEG_PUSH no_sample")
                    return None
                jpeg_buffer = sample.get_buffer()
                if jpeg_buffer is None:
                    return None
                success, mapped = jpeg_buffer.map(Gst.MapFlags.READ)
                if not success:
                    return None
                try:
                    return bytes(mapped.data) or None
                finally:
                    jpeg_buffer.unmap(mapped)
            except Exception as e:
                print(f"Error encoding snapshot JPEG: {e}")
                return None
