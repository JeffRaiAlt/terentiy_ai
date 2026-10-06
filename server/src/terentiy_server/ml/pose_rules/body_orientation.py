"""Правило изменения ориентации корпуса к горизонтальному положению."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext


@dataclass(frozen=True)
class BodyOrientationPositionRule(PoseRule):
    window_seconds: float
    minimum_terminal_angle: float
    minimum_total_change: float
    maximum_backward_delta: float

    def evaluate(self, context: RuleContext) -> str | None:
        """Проверить последовательный наклон в физическом временном окне."""
        current_angle = body_angle(
            context.current, context.keypoint_confidence_threshold,
            context.body_axis_minimum_length_ratio,
        )
        if current_angle is None:
            return None
        window_start = context.current.captured_at - timedelta(seconds=self.window_seconds)
        angles = [
            body_angle(item, context.keypoint_confidence_threshold, context.body_axis_minimum_length_ratio)
            for item in context.history
            if window_start <= item.captured_at <= context.current.captured_at
        ]
        valid = [angle for angle in angles if angle is not None]
        if len(valid) < 2:
            return None
        consistent = all(current - previous >= -self.maximum_backward_delta for previous, current in zip(valid, valid[1:]))
        if current_angle >= self.minimum_terminal_angle and current_angle - valid[0] >= self.minimum_total_change and consistent:
            return f"body_angle={current_angle:.1f}"
        return None
