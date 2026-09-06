from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from terentiy.motion.model import MotionDetectionModel


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MotionRegion:
    """Область движения в координатах исходного кадра."""

    bbox_xyxy: tuple[float, float, float, float]
    area_ratio: float


@dataclass(frozen=True)
class MotionDetectionResult:
    """Независимый результат анализа движения без вывода о наличии человека."""

    success: bool
    background_ready: bool
    motion_present: bool
    regions: list[MotionRegion] = field(default_factory=list)
    changed_area_ratio: float = 0.0
    processing_time_ms: float = 0.0
    error_code: str | None = None


class MotionDetector:
    """Адаптирует OpenCV-модель движения к контракту edge-агента."""

    def __init__(self, model: MotionDetectionModel) -> None:
        """Связать адаптер с одной stateful-моделью сравнения кадров."""
        self._model = model

    def detect(self, image: Any) -> MotionDetectionResult:
        """Обработать один последовательный кадр и зафиксировать метрики."""
        started_at = perf_counter()
        try:
            raw = self._model.analyze(image)
            regions = [
                MotionRegion(region.bbox_xyxy, region.area_ratio)
                for region in raw.regions
            ]
            elapsed_ms = (perf_counter() - started_at) * 1000
            result = MotionDetectionResult(
                success=True,
                background_ready=raw.background_ready,
                motion_present=bool(regions),
                regions=regions,
                changed_area_ratio=raw.changed_area_ratio,
                processing_time_ms=elapsed_ms,
            )
            LOGGER.info(
                "Motion analysis complete | ready=%s | motion=%s | regions=%s | changed_ratio=%.4f | duration_ms=%.1f",
                result.background_ready, result.motion_present, len(regions),
                result.changed_area_ratio, elapsed_ms,
            )
            return result
        except Exception as error:
            LOGGER.exception("Motion analysis failed | error=%s", error)
            return MotionDetectionResult(
                success=False,
                background_ready=False,
                motion_present=False,
                processing_time_ms=(perf_counter() - started_at) * 1000,
                error_code="motion_analysis_failed",
            )

    def reset(self) -> None:
        """Сбросить состояние при открытии новой RTSP-сессии."""
        self._model.reset()
