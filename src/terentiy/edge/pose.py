"""Независимый edge-контракт pose detection без связи с отправкой на backend."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from time import perf_counter

from terentiy.edge.ml import FrameInput, MlAdapter
from terentiy.ml.model import PoseDetectionModel, RawPoseDetection
from terentiy.pose_rules import PoseRuleEngine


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
    # Стабилен только в рамках одной непрерывной сессии tracker-а.
    track_id: int | None = None


@dataclass(frozen=True)
class PersonBox:
    """Bbox общего person detector-а, доступный диагностике даже без pose."""
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    track_id: int | None


@dataclass(frozen=True)
class PoseDetectionResult:
    """Результат pose-инференса; этот тип намеренно не попадает в API backend."""

    success: bool
    people: list[PoseDetection] = field(default_factory=list)
    inference_time_ms: float = 0.0
    model_name: str = "disabled"
    model_version: str = "none"
    error_code: str | None = None
    # Данные диагностики: raw-результат модели до внешних pose-правил.
    raw_people_count: int = 0
    rejected_by_rule: dict[str, int] = field(default_factory=dict)
    person_boxes: list[PersonBox] = field(default_factory=list)


class PoseAdapter(ABC):
    """Граница между orchestration агента и конкретной pose-моделью."""

    @property
    @abstractmethod
    def ready(self) -> bool:
        """Сообщить, доступен ли pose-инференс без вызова модели."""

    @abstractmethod
    def detect(self, frame: FrameInput) -> PoseDetectionResult:
        """Распознать позы только на переданном кадре."""

    def reset_tracking(self) -> None:
        """Сбросить необязательное состояние tracker-а после разрыва видеопотока."""


class ModelPoseAdapter(PoseAdapter):
    """Применяет pose-правила и преобразует raw-результат модели в edge-контракт."""

    def __init__(self, model: PoseDetectionModel, rules: PoseRuleEngine | None = None) -> None:
        """Сохранить модель и независимый от неё набор post-processing правил."""
        self._model = model
        self._rules = rules or PoseRuleEngine()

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
            application = self._rules.apply_with_diagnostics(raw_people)
            # Копируем raw-данные в edge-типы, чтобы контракт не зависел от Ultralytics.
            people = [
                PoseDetection(
                    confidence=person.confidence,
                    keypoints=[
                        PoseKeypoint(point.name, point.x, point.y, point.confidence)
                        for point in person.keypoints
                    ],
                    bbox_xyxy=person.bbox_xyxy,
                    track_id=person.track_id,
                )
                for person in application.people
            ]
            elapsed_ms = (perf_counter() - started_at) * 1000
            LOGGER.debug(
                "Pose pipeline diagnostic | camera=%s | captured_at=%s | model=%s | raw_people=%s | "
                "accepted_people=%s | rejected_by_rules=%s | raw_candidates=%s",
                frame.camera_id, frame.captured_at.isoformat().replace("+00:00", "Z"), self._model.name,
                len(raw_people), len(people), application.rejected_by_rule or "none",
                self._format_raw_people(raw_people),
            )
            return PoseDetectionResult(
                success=True, people=people, inference_time_ms=elapsed_ms,
                model_name=self._model.name, model_version=self._model.version,
                raw_people_count=len(raw_people), rejected_by_rule=application.rejected_by_rule,
            )
        except Exception as error:
            LOGGER.exception("Pose inference failed | camera=%s | error=%s", frame.camera_id, error)
            return PoseDetectionResult(
                success=False, inference_time_ms=(perf_counter() - started_at) * 1000,
                model_name=self._model.name, model_version=self._model.version,
                error_code="pose_inference_failed",
            )

    def reset_tracking(self) -> None:
        """Передать lifecycle-событие модели, если её provider хранит tracker state."""
        self._model.reset_tracking()

    @staticmethod
    def _format_raw_people(people: list[RawPoseDetection]) -> str:
        """Сжато описать raw-кандидатов, не теряя данных о bbox, ID и ширине позы."""
        descriptions: list[str] = []
        for index, person in enumerate(people, start=1):
            keypoints = person.keypoints
            xs = [point.x for point in keypoints]
            span = max(xs) - min(xs) if xs else 0.0
            bbox = "none" if person.bbox_xyxy is None else ",".join(f"{value:.1f}" for value in person.bbox_xyxy)
            track = person.track_id if person.track_id is not None else "none"
            descriptions.append(
                f"P{index}(track={track},conf={person.confidence:.3f},bbox={bbox},"
                f"keypoints={len(keypoints)},span_x={span:.1f})"
            )
        return ";".join(descriptions) or "none"


class TopDownPoseAdapter(PoseAdapter):
    """Запускает любую pose-модель только внутри person bbox от общего detector/tracker."""

    def __init__(self, people: MlAdapter, pose: PoseAdapter, crop_margin_ratio: float = 0.2) -> None:
        if crop_margin_ratio < 0:
            raise ValueError("Pose crop margin must be non-negative")
        self._people, self._pose, self._crop_margin_ratio = people, pose, crop_margin_ratio

    @property
    def ready(self) -> bool:
        return self._people.ready and self._pose.ready

    def detect(self, frame: FrameInput) -> PoseDetectionResult:
        people_result = self._people.detect(frame)
        if not people_result.success:
            return PoseDetectionResult(False, error_code="person_inference_failed")
        all_people: list[PoseDetection] = []
        person_boxes = [PersonBox(item.bbox_xyxy, item.confidence, item.track_id)
                        for item in people_result.detections]
        raw_count = 0
        rejected: dict[str, int] = {}
        inference_ms = people_result.inference_time_ms
        for person in people_result.detections:
            crop, offset = self._crop(frame.image, person.bbox_xyxy)
            if crop is None:
                continue
            pose_result = self._pose.detect(replace(frame, image=crop))
            rotated = False
            if pose_result.success and not pose_result.people:
                # COCO pose чаще обучена на вертикальной фигуре; лежащего человека
                # повторно проверяем в вертикальной ориентации только как fallback.
                import cv2
                pose_result = self._pose.detect(
                    replace(frame, image=cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
                )
                rotated = True
            if not pose_result.success:
                continue
            raw_count += pose_result.raw_people_count
            inference_ms += pose_result.inference_time_ms
            for rule, count in pose_result.rejected_by_rule.items():
                rejected[rule] = rejected.get(rule, 0) + count
            if not pose_result.people:
                continue
            selected = max(pose_result.people, key=lambda candidate: candidate.confidence)
            crop_height = crop.shape[0]
            all_people.append(PoseDetection(
                confidence=selected.confidence,
                keypoints=[PoseKeypoint(
                    point.name,
                    (point.y if rotated else point.x) + offset[0],
                    ((crop_height - 1 - point.x) if rotated else point.y) + offset[1],
                    point.confidence,
                )
                           for point in selected.keypoints],
                bbox_xyxy=person.bbox_xyxy,
                track_id=person.track_id,
            ))
        return PoseDetectionResult(
            success=True, people=all_people, inference_time_ms=inference_ms,
            model_name=self._pose._model.name if isinstance(self._pose, ModelPoseAdapter) else "top-down-pose",
            model_version=self._pose._model.version if isinstance(self._pose, ModelPoseAdapter) else "unknown",
            raw_people_count=raw_count, rejected_by_rule=rejected,
            person_boxes=person_boxes,
        )

    def reset_tracking(self) -> None:
        self._people.reset_tracking()
        self._pose.reset_tracking()

    def _crop(self, image, bbox: tuple[float, float, float, float]):
        """Вырезать bbox с запасом и вернуть crop вместе с его смещением в исходном кадре."""
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            return None, (0, 0)
        height, width = image.shape[:2]
        x1, y1, x2, y2 = bbox
        margin_x, margin_y = (x2 - x1) * self._crop_margin_ratio, (y2 - y1) * self._crop_margin_ratio
        left, top = max(0, int(x1 - margin_x)), max(0, int(y1 - margin_y))
        right, bottom = min(width, int(x2 + margin_x)), min(height, int(y2 + margin_y))
        return (None, (left, top)) if right <= left or bottom <= top else (image[top:bottom, left:right], (left, top))
