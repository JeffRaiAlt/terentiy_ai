"""Правила и provider-independent фильтры качества позы."""

from __future__ import annotations

import math
from dataclasses import replace

from terentiy_server.ml.providers import PoseCandidate
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext, RuleResult, measured_result


class MinimumKeypointConfidenceRule(PoseRule):
    """Проверить минимальную confidence среди оставшихся keypoint."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def evaluate(self, context: RuleContext) -> RuleResult:
        value = min((point.confidence for point in context.current.keypoints), default=None)
        return measured_result(
            rule="minimum_keypoint_confidence", stage="quality", value=value,
            unit="ratio", threshold=self.threshold, weight=0.0,
            parameters={"minimum_confidence": self.threshold},
            skip_reason="no_keypoints" if value is None else None,
        )


class MinimumKeypointSpanRule(PoseRule):
    """Измерить диагональ keypoint bbox с initial/tracked hysteresis."""

    def __init__(self, initial_threshold: float, tracked_threshold: float) -> None:
        self.initial_threshold = initial_threshold
        self.tracked_threshold = tracked_threshold

    def evaluate(self, context: RuleContext) -> RuleResult:
        has_previous = any(item.captured_at < context.current.captured_at for item in context.history)
        threshold = self.tracked_threshold if has_previous else self.initial_threshold
        if not context.current.keypoints:
            value = None
        else:
            xs = [point.x for point in context.current.keypoints]
            ys = [point.y for point in context.current.keypoints]
            value = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        return measured_result(
            rule="minimum_keypoint_span", stage="quality", value=value,
            unit="px", threshold=threshold, weight=0.0,
            parameters={
                "minimum_initial_pixels": self.initial_threshold,
                "minimum_tracked_pixels": self.tracked_threshold,
                "threshold_mode": "tracked" if has_previous else "initial",
            },
            skip_reason="no_keypoints" if value is None else None,
        )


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
