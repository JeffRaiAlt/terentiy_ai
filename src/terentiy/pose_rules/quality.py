"""Правила качества keypoints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from terentiy.ml.model import RawPoseDetection


class KeypointConfidenceRule:
    """Удаляет keypoints с confidence ниже порога, не меняя модельный результат иначе."""

    def __init__(self, threshold: float) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("Pose keypoint confidence threshold must be between 0 and 1")
        self._threshold = threshold

    def apply(self, people: Sequence[RawPoseDetection]) -> list[RawPoseDetection]:
        return [
            replace(
                person,
                keypoints=[point for point in person.keypoints if point.confidence >= self._threshold],
            )
            for person in people
        ]
