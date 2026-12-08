"""CPU-only image quality measurements for a decoded BGR frame."""

from dataclasses import dataclass
from math import ceil, floor, isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class QualitySettings:
    long_side_pixels: int = 640
    dark_threshold: int = 16
    bright_threshold: int = 239
    fast_threshold: int = 20
    bbox_long_side_pixels: int = 256
    bbox_min_side_pixels: int = 16

    def __post_init__(self) -> None:
        if self.long_side_pixels < 16:
            raise ValueError("long_side_pixels must be at least 16")
        if not 0 <= self.dark_threshold < self.bright_threshold <= 255:
            raise ValueError("Expected 0 <= dark_threshold < bright_threshold <= 255")
        if not 1 <= self.fast_threshold <= 255:
            raise ValueError("fast_threshold must be in [1, 255]")
        if not 7 <= self.bbox_min_side_pixels <= self.bbox_long_side_pixels:
            raise ValueError("Expected 7 <= bbox_min_side_pixels <= bbox_long_side_pixels")


class FrameQuality:
    def __init__(self, settings: QualitySettings) -> None:
        self.settings = settings
        self.fast = cv2.FastFeatureDetector_create(
            settings.fast_threshold, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16,
        )

    @staticmethod
    def _resize(gray: np.ndarray, long_side: int) -> np.ndarray:
        height, width = gray.shape
        scale = long_side / max(height, width)
        if scale == 1:
            return gray
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(gray, size, interpolation=interpolation)

    def measure(self, gray: np.ndarray) -> dict[str, float]:
        gray = self._resize(gray, self.settings.long_side_pixels)
        histogram = np.bincount(gray.ravel(), minlength=256)
        cumulative = histogram.cumsum()
        p05, p95 = np.searchsorted(cumulative, [0.05 * gray.size, 0.95 * gray.size])
        return {
            "sharpness_laplacian_var": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
            "brightness_mean": float(gray.mean()),
            "contrast_p95_p05": float(p95 - p05),
            "dark_pixel_ratio": float(cumulative[self.settings.dark_threshold] / gray.size),
            "bright_pixel_ratio": float(
                (gray.size - cumulative[self.settings.bright_threshold - 1]) / gray.size
            ),
        }

    def bbox_fast_corner_density(
        self, gray: np.ndarray, bbox: tuple[float | None, float | None, float | None, float | None],
    ) -> float | None:
        x_min, y_min, x_max, y_max = bbox
        if any(value is None or not isfinite(value) for value in bbox):
            return None
        if x_min >= x_max or y_min >= y_max:
            return None
        height, width = gray.shape
        left, right = max(0, floor(x_min)), min(width, ceil(x_max))
        top, bottom = max(0, floor(y_min)), min(height, ceil(y_max))
        if min(right - left, bottom - top) < self.settings.bbox_min_side_pixels:
            return None
        crop = self._resize(gray[top:bottom, left:right], self.settings.bbox_long_side_pixels)
        if min(crop.shape) < self.settings.bbox_min_side_pixels:
            return None
        return 10_000.0 * len(self.fast.detect(crop, None)) / crop.size
