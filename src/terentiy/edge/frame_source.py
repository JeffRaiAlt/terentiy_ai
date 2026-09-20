from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any


class FrameSourceError(RuntimeError):
    """Фатальная ошибка настройки или декодирования источника кадров."""


class RecoverableFrameSourceError(FrameSourceError):
    """Временная ошибка, после которой источник можно открыть повторно."""


class FrameReadStatus(str, Enum):
    """Однозначный результат одного запроса кадра."""

    FRAME = "frame"
    TEMPORARY_UNAVAILABLE = "temporary_unavailable"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class FrameReadResult:
    """Кадр либо состояние, которое должен обработать общий цикл агента."""

    status: FrameReadStatus
    frame: Any | None = None
    discontinuity: bool = False

    @classmethod
    def available(cls, frame: Any, *, discontinuity: bool = False) -> "FrameReadResult":
        """Создать успешный результат чтения."""
        return cls(FrameReadStatus.FRAME, frame, discontinuity)

    @classmethod
    def temporary_unavailable(cls) -> "FrameReadResult":
        """Сообщить о временном разрыве восстанавливаемого источника."""
        return cls(FrameReadStatus.TEMPORARY_UNAVAILABLE)

    @classmethod
    def exhausted(cls) -> "FrameReadResult":
        """Сообщить о штатном окончании конечного источника."""
        return cls(FrameReadStatus.EXHAUSTED)


class FrameSource(ABC):
    """Независимый от транспорта источник изображений для EdgeAgent."""

    @abstractmethod
    def connect(self) -> None:
        """Подготовить источник к первому чтению, не потребляя кадр."""

    @abstractmethod
    def read(self) -> FrameReadResult:
        """Вернуть один кадр, временную недоступность или окончание данных."""

    @abstractmethod
    def close(self) -> None:
        """Освободить декодер и прочие ресурсы источника."""
