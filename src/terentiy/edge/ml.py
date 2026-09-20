from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from dataclasses import dataclass, field, replace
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
    track_id: int | None = None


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
        self._tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        self._next_track_id = 1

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
            detections = self._assign_track_ids(
                [PersonDetection(item.bbox_xyxy, item.confidence) for item in raw]
            )
            elapsed_ms = (perf_counter() - started_at) * 1000
            LOGGER.info(
                "ML inference complete | camera=%s | captured_at=%s | people=%s | present=%s | max_conf=%.3f | duration_ms=%.1f",
                frame.camera_id, frame.captured_at.isoformat().replace("+00:00", "Z"), len(detections), bool(detections),
                max((item.confidence for item in detections), default=0.0), elapsed_ms,
            )
            LOGGER.debug(
                "Person detector candidates | camera=%s | captured_at=%s | candidates=%s",
                frame.camera_id, frame.captured_at.isoformat().replace("+00:00", "Z"),
                ";".join(
                    "P{}(conf={:.3f},bbox={})".format(
                        index, detection.confidence,
                        ",".join(f"{value:.1f}" for value in detection.bbox_xyxy),
                    )
                    for index, detection in enumerate(detections, start=1)
                ) or "none",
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

    def reset_tracking(self) -> None:
        """Сбросить tracker обёрнутой person-модели после разрыва потока."""
        self.model.reset_tracking()
        self._tracks.clear()
        self._next_track_id = 1

    def _assign_track_ids(self, detections: list[PersonDetection]) -> list[PersonDetection]:
        """Единый IoU tracker для bbox любого person detector-а."""
        unmatched = set(range(len(detections)))
        assigned: dict[int, int] = {}
        candidates = sorted(
            ((self._iou(track_bbox, detection.bbox_xyxy), track_id, index)
             for track_id, (track_bbox, _) in self._tracks.items()
             for index, detection in enumerate(detections)), reverse=True,
        )
        used_tracks: set[int] = set()
        for iou, track_id, index in candidates:
            if iou < 0.2 or track_id in used_tracks or index not in unmatched:
                continue
            assigned[index] = track_id
            used_tracks.add(track_id)
            unmatched.remove(index)
        updated: dict[int, tuple[tuple[float, float, float, float], int]] = {
            track_id: (bbox, missed + 1) for track_id, (bbox, missed) in self._tracks.items()
            if track_id not in used_tracks and missed < 4
        }
        tracked: list[PersonDetection] = []
        for index, detection in enumerate(detections):
            track_id = assigned.get(index)
            if track_id is None:
                track_id, self._next_track_id = self._next_track_id, self._next_track_id + 1
            updated[track_id] = (detection.bbox_xyxy, 0)
            tracked.append(replace(detection, track_id=track_id))
        self._tracks = updated
        return tracked

    @staticmethod
    def _iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
        left, top = max(first[0], second[0]), max(first[1], second[1])
        right, bottom = min(first[2], second[2]), min(first[3], second[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        if intersection == 0:
            return 0.0
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        return intersection / (first_area + second_area - intersection)


class DisabledMlAdapter(ModelMlAdapter):
    """Explicit Stage 0 adapter; preserves the SDD contract without fake detections."""

    def __init__(self) -> None:
        """Создать адаптер с явно отключенной моделью для текущего этапа."""
        super().__init__(DisabledPersonDetectionModel())
