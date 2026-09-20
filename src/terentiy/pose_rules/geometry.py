"""Геометрические правила для pose-кандидатов."""

from __future__ import annotations

from collections.abc import Sequence

from terentiy.ml.model import RawPoseDetection


class MinimumKeypointSpanRule:
    """Отбрасывает скелеты, чьи keypoints слишком узки по горизонтали."""

    def __init__(self, minimum_span_pixels: float) -> None:
        if minimum_span_pixels <= 0:
            raise ValueError("Pose minimum keypoint span must be positive")
        self._minimum_span_pixels = minimum_span_pixels

    def apply(self, people: Sequence[RawPoseDetection]) -> list[RawPoseDetection]:
        return [person for person in people if self._has_minimum_keypoint_span(person)]

    def _has_minimum_keypoint_span(self, person: RawPoseDetection) -> bool:
        if not person.keypoints:
            return False
        horizontal_span = max(point.x for point in person.keypoints) - min(
            point.x for point in person.keypoints
        )
        return horizontal_span >= self._minimum_span_pixels
