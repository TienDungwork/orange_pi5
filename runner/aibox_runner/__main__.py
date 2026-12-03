"""python -m aibox_runner [--engine-cmd "python runner/tools/fake_engine.py"] [--env-file aibox.env] [--no-mqtt]"""
from __future__ import annotations

import logging
import signal
import sys
import threading

from .config import Settings
from .runner import Runner


def main(argv: list[str] | None = None) -> int:
    settings = Settings.load(argv)
    for stream in (sys.stdout, sys.stderr):  # Vietnamese titles in logs on a non-UTF-8 console (Windows)
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    runner = Runner(settings)
    signal.signal(signal.SIGTERM, lambda *_: runner.stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: runner.stop_event.set())
    t = threading.Thread(target=runner.run, name="runner", daemon=True)
    t.start()
    while not runner.stop_event.wait(0.5):  # short waits keep Ctrl+C responsive on Windows
        pass
    runner.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
