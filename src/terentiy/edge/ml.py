from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter
from typing import Any

from terentiy.ml.model import DisabledPersonDetectionModel, PersonDetectionModel


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameInput:
    """Кадр и его контекст на входе ML-слоя агента."""

    camera_id: str
    captured_at: datetime
    image: Any


@dataclass(frozen=True)
class PersonDetection:
    """Одна обнаруженная моделью область с человеком."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class PersonDetectionResult:
    """Стабильный результат ML-анализа, соответствующий SDD-контракту."""

    success: bool
    person_present: bool
    detections: list[PersonDetection] = field(default_factory=list)
    inference_time_ms: float = 0
    model_name: str = "disabled"
    model_version: str = "none"
    error_code: str | None = None

    @property
    def person_count(self) -> int:
        """Вернуть число людей как количество детекций в едином источнике истины."""
        return len(self.detections)


class MlAdapter(ABC):
    """Интерфейс между orchestration edge-агента и конкретной ML-моделью."""

    @property
    @abstractmethod
    def ready(self) -> bool:
        """Показать, можно ли безопасно передавать кадры на инференс."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Вернуть имя подключенной модели."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Вернуть версию подключенной модели."""

    @abstractmethod
    def detect(self, frame: FrameInput) -> PersonDetectionResult:
        """Проанализировать один выбранный кадр по контракту Stage 01."""


class ModelMlAdapter(MlAdapter):
    """Translates a model result into the stable edge-agent contract."""

    def __init__(self, model: PersonDetectionModel) -> None:
        """Связать адаптер с одной конкретной реализацией модели."""
        self.model = model

    @property
    def ready(self) -> bool:
        """Сообщить готовность обернутой модели к инференсу."""
        return self.model.ready

    @property
    def model_name(self) -> str:
        """Вернуть имя обернутой модели."""
        return self.model.name

    @property
    def model_version(self) -> str:
        """Вернуть версию обернутой модели."""
        return self.model.version

    def detect(self, frame: FrameInput) -> PersonDetectionResult:
        """Вызвать модель и привести ее ответ к контракту edge-агента."""
        if not self.model.ready:
            return PersonDetectionResult(
                success=False, person_present=False, model_name=self.model.name,
                model_version=self.model.version, error_code="ml_disabled",
            )
        started_at = perf_counter()
        try:
            raw = self.model.predict(frame.image)
            detections = [PersonDetection(item.bbox_xyxy, item.confidence) for item in raw]
            elapsed_ms = (perf_counter() - started_at) * 1000
            LOGGER.info(
                "ML inference complete | camera=%s | people=%s | present=%s | max_conf=%.3f | duration_ms=%.1f",
                frame.camera_id, len(detections), bool(detections),
                max((item.confidence for item in detections), default=0.0), elapsed_ms,
            )
            return PersonDetectionResult(
                success=True, person_present=bool(detections), detections=detections,
                inference_time_ms=elapsed_ms,
                model_name=self.model.name, model_version=self.model.version,
            )
        except Exception as error:
            LOGGER.exception("ML inference failed | camera=%s | error=%s", frame.camera_id, error)
            return PersonDetectionResult(
                success=False, person_present=False, model_name=self.model.name,
                model_version=self.model.version,
                inference_time_ms=(perf_counter() - started_at) * 1000,
                error_code="inference_failed",
            )


class DisabledMlAdapter(ModelMlAdapter):
    """Explicit Stage 0 adapter; preserves the SDD contract without fake detections."""

    def __init__(self) -> None:
        """Создать адаптер с явно отключенной моделью для текущего этапа."""
        super().__init__(DisabledPersonDetectionModel())
