from __future__ import annotations

import json
import re
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_LOG_DIR = Path("resources/logs")
_RETENTION_DAYS = 30
_LOCK = threading.Lock()
_FILENAME_PATTERN = re.compile(r"^events_(\d{4}-\d{2}-\d{2})\.jsonl$")
_LAST_CLEANUP_DATE: date | None = None


def _ensure_log_dir() -> Path:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    return _LOG_DIR


def _log_file_for(day: date) -> Path:
    return _ensure_log_dir() / f"events_{day.isoformat()}.jsonl"


def _cleanup_old_logs(today: date) -> None:
    global _LAST_CLEANUP_DATE
    if _LAST_CLEANUP_DATE == today:
        return
    cutoff = today - timedelta(days=_RETENTION_DAYS)
    for path in _ensure_log_dir().iterdir():
        if not path.is_file():
            continue
        match = _FILENAME_PATTERN.match(path.name)
        if not match:
            continue
        try:
            file_date = date.fromisoformat(match.group(1))
        except ValueError:
            continue
        if file_date < cutoff:
            try:
                path.unlink()
            except OSError:
                pass
    _LAST_CLEANUP_DATE = today


def log_published_event(*, topic: str, body: dict[str, Any]) -> None:
    """Append a published MQTT event payload to daily JSONL logs."""
    now = datetime.now(timezone.utc)
    today = now.date()
    record = {
        "logged_at": now.isoformat(timespec="milliseconds"),
        "topic": topic,
        "body": body,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _LOCK:
        _cleanup_old_logs(today)
        try:
            with open(_log_file_for(today), "a", encoding="utf-8") as file:
                file.write(line)
        except OSError:
            pass
