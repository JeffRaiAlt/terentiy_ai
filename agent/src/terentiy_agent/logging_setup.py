"""Logging setup owned by the agent package."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | AGENT | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MOSCOW_TIMEZONE = timezone(timedelta(hours=3), name="MSK")


class _MoscowFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=_MOSCOW_TIMEZONE)
        return timestamp.strftime(datefmt or _DATE_FORMAT)


def configure_logging(
    level: str,
    *,
    console: bool,
    file_path: Path | None,
    max_bytes: int,
    backup_count: int,
) -> None:
    """Configure only this process's console/file logging destinations."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported logging level: {level}")
    formatter = _MoscowFormatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    handlers: list[logging.Handler] = []
    if console:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        handlers.append(handler)
    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            file_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        handler.setFormatter(formatter)
        handlers.append(handler)
    if not handlers:
        raise ValueError("At least one logging destination must be enabled")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(numeric_level)
    for handler in handlers:
        root.addHandler(handler)
