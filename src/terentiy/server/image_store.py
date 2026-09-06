from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LatestImage:
    """Последняя согласованная пара YOLO и motion JPEG одного агента."""

    content: bytes
    captured_at: str
    model_name: str
    model_version: str
    detection: dict[str, Any]
    motion_content: bytes
    motion: dict[str, Any]


class InMemoryImageStore:
    """Потокобезопасное RAM-хранилище одной пары изображений на агент."""

    def __init__(self) -> None:
        """Создать пустое хранилище; после перезапуска backend данные исчезают."""
        self._images: dict[str, LatestImage] = {}
        self._lock = threading.RLock()

    def put(self, agent_id: str, image: LatestImage) -> None:
        """Атомарно заменить предыдущее изображение конкретного агента."""
        with self._lock:
            self._images[agent_id] = image

    def get(self, agent_id: str) -> LatestImage | None:
        """Вернуть последнее изображение агента либо None."""
        with self._lock:
            return self._images.get(agent_id)
