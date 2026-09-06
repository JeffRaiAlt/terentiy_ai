from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from terentiy.common.config import MotionConfig


@dataclass(frozen=True)
class RawMotionRegion:
    """Одна область кадра, изменившаяся относительно предыдущего образца."""

    bbox_xyxy: tuple[float, float, float, float]
    area_ratio: float


@dataclass(frozen=True)
class RawMotionAnalysis:
    """Сырой ответ алгоритма движения до edge-адаптера."""

    background_ready: bool
    regions: list[RawMotionRegion] = field(default_factory=list)
    changed_area_ratio: float = 0.0


class MotionDetectionModel(ABC):
    """Контракт stateful-модели, сравнивающей последовательные кадры."""

    @abstractmethod
    def analyze(self, image: Any) -> RawMotionAnalysis:
        """Сравнить кадр с предыдущим образцом и сохранить его для следующего вызова."""

    @abstractmethod
    def reset(self) -> None:
        """Удалить предыдущий кадр, например после переподключения камеры."""


class OpenCvFrameDifferenceMotionModel(MotionDetectionModel):
    """Выделяет движение через absdiff двух последовательных кадров OpenCV."""

    def __init__(self, config: MotionConfig) -> None:
        """Проверить пороги и создать модель без начального фонового кадра."""
        if config.sample_interval_seconds <= 0:
            raise ValueError("Motion sample interval must be positive")
        if config.processing_width <= 0:
            raise ValueError("Motion processing width must be positive")
        if not 0 <= config.pixel_threshold <= 255:
            raise ValueError("Motion pixel threshold must be between 0 and 255")
        if not 0 <= config.min_area_ratio <= 1:
            raise ValueError("Motion minimum area ratio must be between 0 and 1")
        if not 0 <= config.ignore_top_ratio < 1:
            raise ValueError("Motion ignored top ratio must be between 0 and 1")
        if config.blur_kernel_size <= 0 or config.blur_kernel_size % 2 == 0:
            raise ValueError("Motion blur kernel size must be a positive odd number")
        if config.dilation_iterations < 0:
            raise ValueError("Motion dilation iterations must not be negative")
        self._config = config
        self._previous_gray: Any | None = None

    def analyze(self, image: Any) -> RawMotionAnalysis:
        """Найти достаточно крупные области изменения и вернуть исходные координаты."""
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise ValueError("Motion input must be an OpenCV image")
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for motion detection") from error

        original_height, original_width = image.shape[:2]
        scale = min(1.0, self._config.processing_width / original_width)
        processing_width = max(1, round(original_width * scale))
        processing_height = max(1, round(original_height * scale))
        resized = cv2.resize(image, (processing_width, processing_height))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(
            gray,
            (self._config.blur_kernel_size, self._config.blur_kernel_size),
            0,
        )

        previous_gray = self._previous_gray
        self._previous_gray = gray
        if previous_gray is None:
            return RawMotionAnalysis(background_ready=False)

        difference = cv2.absdiff(previous_gray, gray)
        _threshold, mask = cv2.threshold(
            difference, self._config.pixel_threshold, 255, cv2.THRESH_BINARY
        )
        ignored_rows = round(processing_height * self._config.ignore_top_ratio)
        if ignored_rows:
            # Часы камеры и Channel 1 меняются независимо от движения в комнате.
            mask[:ignored_rows, :] = 0
        mask = cv2.dilate(
            mask, None, iterations=self._config.dilation_iterations
        )
        contours, _hierarchy = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        processing_area = float(processing_width * processing_height)
        minimum_area = processing_area * self._config.min_area_ratio
        regions: list[RawMotionRegion] = []
        changed_area = 0.0
        coordinate_scale = 1.0 / scale
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < minimum_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            changed_area += area
            regions.append(RawMotionRegion(
                bbox_xyxy=(
                    x * coordinate_scale,
                    y * coordinate_scale,
                    (x + width) * coordinate_scale,
                    (y + height) * coordinate_scale,
                ),
                area_ratio=area / processing_area,
            ))
        regions.sort(key=lambda region: region.area_ratio, reverse=True)
        return RawMotionAnalysis(
            background_ready=True,
            regions=regions,
            changed_area_ratio=min(changed_area / processing_area, 1.0),
        )

    def reset(self) -> None:
        """Забыть предыдущий кадр, чтобы не сравнивать разные RTSP-сессии."""
        self._previous_gray = None
