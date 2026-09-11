"""Независимый edge-контракт pose detection без связи с отправкой на backend."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from time import perf_counter

from terentiy.edge.ml import FrameInput
from terentiy.ml.model import PoseDetectionModel


# Отдельный logger позволяет отфильтровать pose-диагностику в общем журнале.
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoseKeypoint:
    """Именованная keypoint человека в пикселях исходного кадра."""

    name: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class PoseDetection:
    """Полный набор keypoints одного человека."""

    confidence: float
    keypoints: list[PoseKeypoint]
    # Bbox необязателен: bottom-up и MediaPipe модели могут его не возвращать.
    bbox_xyxy: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class PoseDetectionResult:
    """Результат pose-инференса; этот тип намеренно не попадает в API backend."""

    success: bool
    people: list[PoseDetection] = field(default_factory=list)
    inference_time_ms: float = 0.0
    model_name: str = "disabled"
    model_version: str = "none"
    error_code: str | None = None


class PoseAdapter(ABC):
    """Граница между orchestration агента и конкретной pose-моделью."""

    @property
    @abstractmethod
    def ready(self) -> bool:
        """Сообщить, доступен ли pose-инференс без вызова модели."""

    @abstractmethod
    def detect(self, frame: FrameInput) -> PoseDetectionResult:
        """Распознать позы только на переданном кадре."""


class ModelPoseAdapter(PoseAdapter):
    """Преобразует внутренний результат pose-модели в стабильный edge-контракт."""

    def __init__(self, model: PoseDetectionModel) -> None:
        """Сохранить одну внедрённую реализацию pose-модели."""
        self._model = model

    @property
    def ready(self) -> bool:
        """Делегировать готовность модели, ничего не кэшируя."""
        return self._model.ready

    def detect(self, frame: FrameInput) -> PoseDetectionResult:
        """Измерить инференс и перевести raw keypoints в edge-типы."""
        # Не вызываем неготовую модель: error_code отличает это от пустого кадра.
        if not self._model.ready:
            return PoseDetectionResult(
                success=False, model_name=self._model.name,
                model_version=self._model.version, error_code="pose_disabled",
            )
        # Таймер включает ровно вызов модели и преобразование её ответа.
        started_at = perf_counter()
        try:
            raw_people = self._model.predict(frame.image)
            # Копируем raw-данные в edge-типы, чтобы контракт не зависел от Ultralytics.
            people = [
                PoseDetection(
                    confidence=person.confidence,
                    keypoints=[
                        PoseKeypoint(point.name, point.x, point.y, point.confidence)
                        for point in person.keypoints
                    ],
                    bbox_xyxy=person.bbox_xyxy,
                )
                for person in raw_people
            ]
            elapsed_ms = (perf_counter() - started_at) * 1000
            return PoseDetectionResult(
                success=True, people=people, inference_time_ms=elapsed_ms,
                model_name=self._model.name, model_version=self._model.version,
            )
        except Exception as error:
            LOGGER.exception("Pose inference failed | camera=%s | error=%s", frame.camera_id, error)
            return PoseDetectionResult(
                success=False, inference_time_ms=(perf_counter() - started_at) * 1000,
                model_name=self._model.name, model_version=self._model.version,
                error_code="pose_inference_failed",
            )
