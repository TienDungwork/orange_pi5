"""Engine child process: spawn with the production env, restart with backoff, replay desired state, JSON lines."""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from typing import Any, Callable

from .protocol import EmbedResult, Log, Message, ModelsMsg, Snap, dumps, parse_line

LOG = logging.getLogger("aibox.engine")


def engine_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    # ffmpeg allocates/frees a 1280x720 RGB frame (~2.7 MB) per frame; glibc's dynamic mmap threshold then keeps
    # those blocks in arenas and RSS creeps up (~2 MB/min per decoder). A fixed threshold returns them to the OS
    # immediately. Inherited by the engine's ffmpeg children.
    env.setdefault("MALLOC_MMAP_THRESHOLD_", "131072")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    env.setdefault("PYTHONUNBUFFERED", "1")  # fake engine
    return env


class EngineManager:
    """Keeps the engine alive. Callers set the *desired* models/cameras; the manager sends only the difference
    (model/camera/del commands) and replays everything after a restart."""

    def __init__(self, cmd: list[str], *, on_message: Callable[[Message], None], stop_event: threading.Event,
                 cwd: str | None = None):
        self.cmd = cmd
        self.cwd = cwd
        self.on_message = on_message
        self.stop_event = stop_event
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.running = False
        self.loaded: list[str] = []
        self.failed: dict[str, str] = {}
        self._write_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._desired_models: dict[str, dict[str, Any]] = {}
        self._desired_cams: dict[str, dict[str, Any]] = {}
        self._sent_models: dict[str, dict[str, Any]] = {}
        self._sent_cams: dict[str, dict[str, Any]] = {}
        self._waiters: dict[str, tuple[threading.Event, list]] = {}
        self._discard: set[str] = set()  # snaps nobody will read: the file is deleted when it arrives
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    # ------------------------------------------------------------------ desired state
    def apply(self, models: dict[str, dict[str, Any]], cameras: dict[str, dict[str, Any]]) -> None:
        with self._state_lock:
            self._desired_models = dict(models)
            self._desired_cams = dict(cameras)
            self._sync_locked()

    def _sync_locked(self) -> None:
        if not self.running:
            return
        for mid, cmd in self._desired_models.items():
            if self._sent_models.get(mid) != cmd and self._send(cmd):
                self._sent_models[mid] = cmd
        for cid in [c for c in self._sent_cams if c not in self._desired_cams]:
            if self._send({"cmd": "del", "id": cid}):
                del self._sent_cams[cid]
        for cid, cmd in self._desired_cams.items():
            if self._sent_cams.get(cid) != cmd and self._send(cmd):
                self._sent_cams[cid] = cmd
        # models no longer used are not unloaded (no protocol command); they stop running without cameras

    def camera_ids(self) -> set[str]:
        with self._state_lock:
            return set(self._desired_cams)

    # ------------------------------------------------------------------ request/response (snap, embed)
    def request(self, cmd: dict[str, Any], timeout: float) -> Any:
        req = str(cmd["req"])
        ev = threading.Event()
        box: list = []
        self._waiters[req] = (ev, box)
        try:
            if not self._send(cmd):
                return None
            ev.wait(timeout)
            return box[0] if box else None
        finally:
            self._waiters.pop(req, None)

    def snap(self, cam: str, req: str, timeout: float = 2.0) -> Snap | None:
        return self.request({"cmd": "snap", "id": cam, "req": req}, timeout)

    def send_snap(self, cam: str, req: str) -> threading.Event:
        """Fire the snap now (as close to the event frame as possible); collect later with wait_snap()."""
        ev = threading.Event()
        self._waiters[req] = (ev, [])
        if not self._send({"cmd": "snap", "id": cam, "req": req}):
            ev.set()
        return ev

    def discard_snap(self, req: str) -> None:
        """A snap requested with send_snap() that will not be used: delete its file (now or when it arrives)."""
        w = self._waiters.get(req)
        if w is None:
            return
        if w[1]:
            self._waiters.pop(req, None)
            _unlink(w[1][0].path)
        else:
            self._discard.add(req)

    def wait_snap(self, req: str, timeout: float) -> Snap | None:
        w = self._waiters.get(req)
        if w is None:
            return None
        try:
            w[0].wait(timeout)
            return w[1][0] if w[1] else None
        finally:
            self._waiters.pop(req, None)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._send({"cmd": "quit"})
        proc = self.proc
        if proc is not None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self._thread.join(timeout=15)

    def _send(self, cmd: dict[str, Any]) -> bool:
        with self._write_lock:
            proc = self.proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                return False
            try:
                proc.stdin.write((dumps(cmd) + "\n").encode("utf-8"))
                proc.stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def _spawn(self) -> None:
        LOG.info("starting engine: %s", " ".join(self.cmd))
        with self._write_lock:
            self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, cwd=self.cwd, env=engine_env(), bufsize=0)
        threading.Thread(target=self._pump_stderr, args=(self.proc,), name="engine-stderr", daemon=True).start()
        with self._state_lock:
            self._sent_models.clear()
            self._sent_cams.clear()
            self.loaded, self.failed = [], {}
            self.running = True
            self._sync_locked()

    @staticmethod
    def _pump_stderr(proc: subprocess.Popen) -> None:
        for raw in proc.stderr:
            LOG.info("engine: %s", raw.decode("utf-8", errors="replace").rstrip())

    def _run(self) -> None:
        backoff = 1.0
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self._spawn()
            except OSError as exc:
                LOG.error("cannot start engine %s: %s", self.cmd, exc)
                self.proc = None
            proc = self.proc
            if proc is not None:
                for raw in proc.stdout:
                    try:
                        self.handle_line(raw.decode("utf-8", errors="replace"))
                    except Exception:
                        LOG.exception("bad engine line: %.200s", raw)
                code = proc.wait()
            else:
                code = None
            with self._state_lock:
                self.running = False
            for ev, _ in list(self._waiters.values()):
                ev.set()
            if self.stop_event.is_set():
                break
            self.restarts += 1
            backoff = 1.0 if time.monotonic() - started > 60 else min(30.0, backoff * 2)
            LOG.error("engine exited with code %s; restarting in %.0fs", code, backoff)
            self.stop_event.wait(backoff)

    def handle_line(self, line: str) -> None:
        msg = parse_line(line)
        if msg is None:
            if line.strip():
                LOG.debug("engine (non-protocol): %.300s", line.rstrip())
            return
        if isinstance(msg, Snap) and msg.req in self._discard:
            self._discard.discard(msg.req)
            self._waiters.pop(msg.req, None)
            _unlink(msg.path)
            return
        if isinstance(msg, (Snap, EmbedResult)):
            w = self._waiters.get(msg.req)
            if w is not None:
                w[1].append(msg)
                w[0].set()
            return
        if isinstance(msg, ModelsMsg):
            self.loaded, self.failed = list(msg.loaded), dict(msg.failed)
            for mid, err in msg.failed.items():
                LOG.error("engine failed to load model %s: %s", mid, err)
        elif isinstance(msg, Log):
            level = {"error": logging.ERROR, "warn": logging.WARNING, "warning": logging.WARNING,
                     "debug": logging.DEBUG}.get(msg.level.lower(), logging.INFO)
            LOG.log(level, "engine: %s", msg.msg)
            return
        self.on_message(msg)


def _unlink(path: str | None) -> None:
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass
