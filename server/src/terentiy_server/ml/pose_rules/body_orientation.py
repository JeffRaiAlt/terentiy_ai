"""Правило изменения ориентации корпуса к горизонтальному положению."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext, RuleResult, measured_result


@dataclass(frozen=True)
class BodyOrientationPositionRule(PoseRule):
    window_seconds: float
    minimum_terminal_angle: float
    minimum_total_change: float
    maximum_backward_delta: float
    stage: str = "candidate"
    weight: float = 1.0

    def evaluate(self, context: RuleContext) -> RuleResult:
        """Проверить последовательный наклон в физическом временном окне."""
        current_angle = body_angle(
            context.current, context.keypoint_confidence_threshold,
            context.body_axis_minimum_length_ratio,
        )
        if current_angle is None:
            return measured_result(rule="body_orientation_change", stage=self.stage, value=None, unit="deg",
                                   threshold=self.minimum_total_change, weight=self.weight,
                                   parameters={"window_seconds": self.window_seconds, "terminal_angle": self.minimum_terminal_angle,
                                               "minimum_total_change": self.minimum_total_change}, skip_reason="no_body_axis")
        window_start = context.current.captured_at - timedelta(seconds=self.window_seconds)
        angles = [
            body_angle(item, context.keypoint_confidence_threshold, context.body_axis_minimum_length_ratio)
            for item in context.history
            if window_start <= item.captured_at <= context.current.captured_at
        ]
        valid = [angle for angle in angles if angle is not None]
        if len(valid) < 2:
            return measured_result(rule="body_orientation_change", stage=self.stage, value=None, unit="deg",
                                   threshold=self.minimum_total_change, weight=self.weight,
                                   parameters={"window_seconds": self.window_seconds, "terminal_angle": self.minimum_terminal_angle,
                                               "minimum_total_change": self.minimum_total_change}, skip_reason="insufficient_history")
        consistent = all(current - previous >= -self.maximum_backward_delta for previous, current in zip(valid, valid[1:]))
        change = current_angle - valid[0]
        result = measured_result(rule="body_orientation_change", stage=self.stage, value=change, unit="deg",
                                 threshold=self.minimum_total_change, weight=self.weight,
                                 parameters={"window_seconds": self.window_seconds, "terminal_angle": self.minimum_terminal_angle,
                                             "minimum_total_change": self.minimum_total_change,
                                             "terminal_angle_value": current_angle, "consistent": consistent})
        return result if current_angle >= self.minimum_terminal_angle and consistent else RuleResult(
            result.rule, result.stage, result.value, result.unit, result.threshold, False, result.margin,
            result.score * (min(1.0, current_angle / self.minimum_terminal_angle) if consistent else 0.0),
            result.weight, None if consistent else "orientation_not_consistent", result.parameters)
