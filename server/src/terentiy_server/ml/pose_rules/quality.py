"""Прежние provider-independent фильтры качества pose-кандидатов."""

from __future__ import annotations

import math
from dataclasses import replace

from terentiy_server.ml.providers import PoseCandidate


def filter_keypoint_confidence(candidate: PoseCandidate, threshold: float) -> PoseCandidate:
    """Удалить слабые точки до геометрических правил и tracker-а."""
    return replace(candidate, keypoints=tuple(point for point in candidate.keypoints if point.confidence >= threshold))


def has_minimum_keypoint_span(candidate: PoseCandidate, minimum_span_pixels: float) -> bool:
    """Отклонить пустой или слишком малый скелет по диагонали keypoint bbox."""
    if not candidate.keypoints:
        return False
    xs = [point.x for point in candidate.keypoints]
    ys = [point.y for point in candidate.keypoints]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys)) >= minimum_span_pixels
