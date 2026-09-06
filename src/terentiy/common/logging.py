from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(component)-6s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class ComponentFilter(logging.Filter):
    """Добавляет название запущенного компонента в каждую строку журнала."""

    def __init__(self, component: str) -> None:
        """Сохранить короткую метку процесса: SERVER, AGENT или MOBILE."""
        super().__init__()
        self._component = component

    def filter(self, record: logging.LogRecord) -> bool:
        """Дополнить запись полем, используемым общим форматтером."""
        record.component = self._component
        return True


def configure_logging(
    component: str,
    level: str = "INFO",
    *,
    console: bool = True,
    file_path: Path | None = None,
) -> None:
    """Настроить консольный и/или ротируемый файловый журнал компонента."""
    normalized_level = level.upper()
    numeric_level = getattr(logging, normalized_level, None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported logging level: {level}")

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    component_filter = ComponentFilter(component.upper())
    handlers: list[logging.Handler] = []

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.addFilter(component_filter)
        handlers.append(console_handler)

    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            file_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(component_filter)
        handlers.append(file_handler)

    if not handlers:
        raise ValueError("At least one logging destination must be enabled")

    root = logging.getLogger()
    root.handlers.clear()
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(numeric_level)

    # Сторонняя библиотека пишет много внутренних сообщений на INFO. Для
    # диагностики Terentiy достаточно наших итогов каждого инференса.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
