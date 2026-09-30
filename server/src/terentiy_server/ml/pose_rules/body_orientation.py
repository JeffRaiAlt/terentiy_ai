"""Правило изменения ориентации корпуса к горизонтальному положению."""

from __future__ import annotations

from dataclasses import dataclass

from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext


@dataclass(frozen=True)
class BodyOrientationPositionRule(PoseRule):
    window_observations: int
    minimum_terminal_angle: float
    minimum_total_change: float
    maximum_backward_delta: float

    def evaluate(self, context: RuleContext) -> str | None:
        angles = [body_angle(item, context.keypoint_confidence_threshold) for item in context.history[-self.window_observations:]]
        valid = [angle for angle in angles if angle is not None]
        if len(valid) < 2:
            return None
        consistent = all(current - previous >= -self.maximum_backward_delta for previous, current in zip(valid, valid[1:]))
        if valid[-1] >= self.minimum_terminal_angle and valid[-1] - valid[0] >= self.minimum_total_change and consistent:
            return f"body_angle={valid[-1]:.1f}"
        return None
