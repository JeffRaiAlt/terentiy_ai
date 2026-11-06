"""Единая настройка текстовых operational-логов серверных процессов."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from terentiy_server.diagnostics.frame_context import FrameContextFilter


class _MoscowFormatter(logging.Formatter):
    """Показывать время в MSK, одинаково для API, worker и отчётов оператора."""
    _timezone = timezone(timedelta(hours=3), name="MSK")

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return datetime.fromtimestamp(record.created, self._timezone).strftime(
            datefmt or "%Y-%m-%d %H:%M:%S"
        )


def configure_logging(
    level: str,
    *,
    process_name: str,
    console: bool,
    file_path: Path | None,
    max_bytes: int,
    backup_count: int,
) -> None:
    """Настроить console и/или rotating file handler текущего процесса.

    Функция заменяет handlers root logger намеренно: API и worker запускаются
    отдельными процессами, поэтому каждый получает конфигурацию из своего TOML
    без накопления дублирующих handler при повторной композиции в тестах/IDE.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported logging level: {level}")
    formatter = _MoscowFormatter(
        f"%(asctime)s | %(levelname)-8s | {process_name} | %(name)s | frame_id=%(frame_id)s | %(message)s"
    )
    handlers: list[logging.Handler] = []
    if console:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        handlers.append(handler)
    if file_path is not None:
        # Каталог создаётся до handler: первая запись лога не должна падать из-за
        # отсутствующего ``var/logs`` после чистой локальной установки.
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
        handler.addFilter(FrameContextFilter())
        root.addHandler(handler)

    # Uvicorn normally configures these loggers separately, so its startup and
    # HTTP access records bypass the root file handler.  Make them propagate to
    # the process-specific handlers configured above instead.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.setLevel(numeric_level)
        logger.propagate = True
