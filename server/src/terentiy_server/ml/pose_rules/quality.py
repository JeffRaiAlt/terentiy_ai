"""Правила и provider-independent фильтры качества позы."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from statistics import median

from terentiy_server.ml.providers import PoseCandidate
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext, RuleResult, measured_result


@dataclass(frozen=True)
class PoseSuitability:
    rejection: str | None
    retry_reasons: tuple[str, ...]
    rank: tuple[int, int, int, int, float]


def pose_suitability(
    candidate: PoseCandidate, minimum_span: float, minimum_axis_pixels: float,
    reference_axis: float | None = None, maximum_scale_ratio: float = 2.0,
) -> PoseSuitability:
    """Assess anatomical support without preferring a falling/lying pose.

    Confidence alone cannot make an elbow-only skeleton usable. Torso support
    is required; missing legs or a sudden change of torso scale triggers an
    alternative inference. Scale inconsistency is a ranking signal, not a veto
    on real rapid motion. All coordinates must already be in the same frame.
    """
    points = {p.name: p for p in candidate.keypoints}
    invalid = not math.isfinite(candidate.confidence) or any(
        not all(math.isfinite(v) for v in (p.x, p.y, p.confidence)) for p in points.values()
    )
    lengths = [math.hypot(points[f"{side}_hip"].x - points[f"{side}_shoulder"].x,
                          points[f"{side}_hip"].y - points[f"{side}_shoulder"].y)
               for side in ("left", "right")
               if f"{side}_hip" in points and f"{side}_shoulder" in points]
    has_torso_pair = bool(lengths)
    lengths = [length for length in lengths if length >= minimum_axis_pixels and length > 0]
    torso_count = len(points.keys() & {"left_shoulder", "right_shoulder", "left_hip", "right_hip"})
    lower_count = len(points.keys() & {"left_knee", "right_knee", "left_ankle", "right_ankle"})
    rejection = ("invalid_keypoints" if invalid else "minimum_keypoint_span"
                 if not has_minimum_keypoint_span(candidate, minimum_span) else
                 "insufficient_torso_support" if not has_torso_pair else None)
    reasons = []
    if rejection:
        reasons.append(rejection)
    if torso_count < 4:
        reasons.append("incomplete_torso")
    if lower_count == 0:
        reasons.append("missing_lower_body")
    if has_torso_pair and not lengths:
        reasons.append("unreliable_body_axis")
    consistent = bool(lengths)
    if lengths and reference_axis is not None and reference_axis > 0:
        axis = median(lengths)
        consistent = max(axis / reference_axis, reference_axis / axis) <= maximum_scale_ratio
        if not consistent:
            reasons.append("body_scale_jump")
    return PoseSuitability(rejection, tuple(reasons),
                           (int(consistent), torso_count, lower_count, len(points),
                            candidate.confidence if not invalid else 0.0))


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
