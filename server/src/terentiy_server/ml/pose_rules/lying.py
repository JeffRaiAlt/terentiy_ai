"""Статические признаки подтверждения: человек остаётся в лежачем положении."""

from __future__ import annotations

from dataclasses import dataclass, field

from terentiy_server.ml.pose_rules.aspect_ratio import AspectRatioPositionRule
from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext, RuleResult, measured_result


@dataclass(frozen=True)
class TerminalBodyAngleRule(PoseRule):
    minimum_angle: float
    weight: float = 1.0

    def evaluate(self, context: RuleContext) -> RuleResult:
        angle = body_angle(context.current, context.keypoint_confidence_threshold, context.body_axis_minimum_length_ratio)
        return measured_result(rule="terminal_body_angle", stage="confirmation", value=angle, unit="deg",
                               threshold=self.minimum_angle, weight=self.weight,
                               parameters={"minimum_angle": self.minimum_angle},
                               skip_reason="no_body_axis" if angle is None else None)


@dataclass(frozen=True)
class HipBelowBaselineRule(PoseRule):
    minimum_drop_body_heights: float
    weight: float = 1.0

    def evaluate(self, context: RuleContext) -> RuleResult:
        baseline = context.candidate_baseline
        if baseline is None:
            return measured_result(
                rule="hip_below_baseline", stage="confirmation", value=None,
                unit="bbox_height", threshold=self.minimum_drop_body_heights,
                weight=self.weight,
                parameters={"minimum_drop_body_heights": self.minimum_drop_body_heights},
                skip_reason="no_candidate_baseline",
            )
        points = {point.name: point for point in context.current.keypoints if point.confidence >= context.keypoint_confidence_threshold}
        hips = [points[name].y for name in ("left_hip", "right_hip") if name in points]
        baseline_points = {
            point.name: point for point in baseline.keypoints
            if point.confidence >= context.keypoint_confidence_threshold
        }
        baseline_hips = [baseline_points[name].y for name in ("left_hip", "right_hip") if name in baseline_points]
        if not hips or not baseline_hips:
            return measured_result(rule="hip_below_baseline", stage="confirmation", value=None, unit="bbox_height",
                                   threshold=self.minimum_drop_body_heights, weight=self.weight,
                                   parameters={"minimum_drop_body_heights": self.minimum_drop_body_heights}, skip_reason="no_hips")
        current_y = sum(hips) / len(hips)
        baseline_y = sum(baseline_hips) / len(baseline_hips)
        baseline_height = baseline.bbox_xyxy[3] - baseline.bbox_xyxy[1]
        if baseline_height <= 0:
            return measured_result(rule="hip_below_baseline", stage="confirmation", value=None, unit="bbox_height", threshold=self.minimum_drop_body_heights, weight=self.weight, parameters={"minimum_drop_body_heights": self.minimum_drop_body_heights}, skip_reason="no_baseline_hips")
        return measured_result(rule="hip_below_baseline", stage="confirmation", value=(current_y - baseline_y) / baseline_height,
                               unit="bbox_height", threshold=self.minimum_drop_body_heights, weight=self.weight,
                               parameters={"minimum_drop_body_heights": self.minimum_drop_body_heights})


@dataclass(frozen=True)
class LowerBodyAtUpperBodyLevelRule(PoseRule):
    """Проверить, что колено или лодыжка поднялись к уровню плеч или головы."""

    maximum_below_upper_body_baseline_heights: float
    weight: float = 1.0

    def evaluate(self, context: RuleContext) -> RuleResult:
        baseline = context.candidate_baseline
        if baseline is None:
            return self._skipped("no_candidate_baseline")
        baseline_height = baseline.bbox_xyxy[3] - baseline.bbox_xyxy[1]
        if baseline_height <= 0:
            return self._skipped("invalid_baseline_bbox")
        points = {
            point.name: point for point in context.current.keypoints
            if point.confidence >= context.keypoint_confidence_threshold
        }
        shoulders = [points[name] for name in ("left_shoulder", "right_shoulder") if name in points]
        if shoulders:
            upper_y = sum(point.y for point in shoulders) / len(shoulders)
            upper_source = "+".join(point.name for point in shoulders)
        elif (nose := points.get("nose")) is not None:
            upper_y, upper_source = nose.y, "nose"
        else:
            return self._skipped("no_upper_body_point")
        ankles = [points[name] for name in ("left_ankle", "right_ankle") if name in points]
        knees = [points[name] for name in ("left_knee", "right_knee") if name in points]
        lower_points, lower_kind = (ankles, "ankle") if ankles else (knees, "knee")
        if not lower_points:
            return self._skipped("no_lower_body_point", {"upper_source": upper_source})
        # При паре точек обе должны достичь уровня верхней части тела. Поэтому
        # выбираем наиболее низкую из них; одиночная точка — лишь fallback.
        lower = max(lower_points, key=lambda point: point.y)
        value = (upper_y - lower.y) / baseline_height
        threshold = -self.maximum_below_upper_body_baseline_heights
        passed = value >= threshold
        return RuleResult(
            "lower_body_at_upper_body_level", "confirmation", value, "baseline_bbox_height", threshold,
            passed, (value - threshold) / max(self.maximum_below_upper_body_baseline_heights, 1e-9),
            1.0 if passed else 0.0, self.weight, None,
            {"maximum_below_upper_body_baseline_heights": self.maximum_below_upper_body_baseline_heights,
             "upper_source": upper_source, "lower_source": lower.name,
             "lower_source_mode": f"{'both' if len(lower_points) == 2 else 'single'}_{lower_kind}",
             "available_lower_body_points": len(lower_points)},
        )

    def _skipped(self, reason: str, parameters: dict[str, str] | None = None) -> RuleResult:
        return RuleResult(
            "lower_body_at_upper_body_level", "confirmation", None, "baseline_bbox_height", None,
            False, None, 0.0, self.weight, reason, parameters or {},
        )


@dataclass(frozen=True)
class HeadAtHipRule(PoseRule):
    weight: float = 1.0

    def evaluate(self, context: RuleContext) -> RuleResult:
        points = {point.name: point for point in context.current.keypoints if point.confidence >= context.keypoint_confidence_threshold}
        head, hips = points.get("nose"), [points[name] for name in ("left_hip", "right_hip") if name in points]
        if head is None or not hips:
            return measured_result(rule="head_at_hip", stage="confirmation", value=None, unit="relative_y", threshold=0, weight=self.weight, parameters={}, skip_reason="no_head_or_hips")
        value = head.y - sum(item.y for item in hips) / len(hips)
        return RuleResult("head_at_hip", "confirmation", value, "px", 0, value >= 0, None,
                          1.0 if value >= 0 else 0.0, self.weight, None, {})


@dataclass(frozen=True)
class LyingPositionRule(PoseRule):
    """Признать позу лежачей по bbox либо по оси тела и падению таза.

    Правило является условием подтверждения, а не дополнительным голосом в
    confirmation score. Поэтому его вес всегда нулевой: отдельные измерения
    ``aspect_ratio``, ``terminal_body_angle`` и ``hip_below_baseline`` по-прежнему
    участвуют в score и остаются видны в диагностике.
    """

    minimum_aspect_ratio: float
    minimum_terminal_angle: float
    minimum_hip_drop_body_heights: float
    use_aspect_ratio: bool = True
    use_lower_body_at_upper_body_level: bool = True
    maximum_lower_body_below_upper_body_baseline_heights: float = 0.2
    # Это gate confirmation, а не ещё один голос в его score. Поле оставлено
    # явным, чтобы все PoseRule имели одинаковый доступный контракт веса.
    weight: float = field(default=0.0, init=False)

    def evaluate(self, context: RuleContext) -> RuleResult:
        aspect = AspectRatioPositionRule(self.minimum_aspect_ratio).evaluate(context)
        terminal_angle = TerminalBodyAngleRule(self.minimum_terminal_angle).evaluate(context)
        hip_below_baseline = HipBelowBaselineRule(self.minimum_hip_drop_body_heights).evaluate(context)
        lower_body = LowerBodyAtUpperBodyLevelRule(
            self.maximum_lower_body_below_upper_body_baseline_heights,
        ).evaluate(context)
        if self.use_aspect_ratio and aspect.passed:
            reason = "bbox_horizontal"
        elif terminal_angle.passed and hip_below_baseline.passed:
            reason = "axis_horizontal_and_hip_dropped"
        elif self.use_lower_body_at_upper_body_level and lower_body.passed and hip_below_baseline.passed:
            reason = "lower_body_at_upper_body_level_and_hip_dropped"
        else:
            # OR of alternative evidence branches, each with known/unknown
            # inputs. A failed bbox branch does not veto missing leg evidence.
            def conjunction(*results: RuleResult) -> bool | None:
                if any(result.value is not None and not result.passed for result in results):
                    return False
                if any(result.value is None for result in results):
                    return None
                return True

            branches = [conjunction(terminal_angle, hip_below_baseline)]
            if self.use_aspect_ratio:
                branches.append(conjunction(aspect))
            if self.use_lower_body_at_upper_body_level:
                branches.append(conjunction(lower_body, hip_below_baseline))
            unknown = any(branch is None for branch in branches)
            unavailable = [result.rule for result in (terminal_angle, hip_below_baseline, lower_body)
                           if result.value is None]
            return RuleResult(
                "lying_position", "confirmation", None if unknown else 0.0, "boolean", 1.0,
                False, None if unknown else -1.0, 0.0, self.weight,
                "insufficient_pose_evidence" if unknown else "not_horizontal_bbox_or_axis_and_hip_dropped",
                {"aspect_ratio_enabled": self.use_aspect_ratio, "aspect_ratio_passed": aspect.passed,
                 "terminal_angle_passed": terminal_angle.passed, "hip_below_baseline_passed": hip_below_baseline.passed,
                 "lower_body_at_upper_body_level_enabled": self.use_lower_body_at_upper_body_level,
                 "lower_body_at_upper_body_level_passed": lower_body.passed,
                 "evidence_state": "unknown" if unknown else "negative", "unavailable_rules": unavailable},
            )
        return RuleResult(
            "lying_position", "confirmation", 1.0, "boolean", 1.0, True, 0.0, 1.0, self.weight, None,
            {"reason": reason, "evidence_state": "positive"},
        )
