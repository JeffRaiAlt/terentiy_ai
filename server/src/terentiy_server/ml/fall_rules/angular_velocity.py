"""Правило подтверждения падения по угловой скорости корпуса."""

from __future__ import annotations

from dataclasses import dataclass

from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext


@dataclass(frozen=True)
class AngularVelocityFallRule(PoseRule):
    terminal_angle: float
    minimum_speed: float

    def evaluate(self, context: RuleContext) -> str | None:
        if len(context.history) < 2:
            return None
        previous = context.history[-2]
        elapsed = (context.current.captured_at - previous.captured_at).total_seconds()
        if elapsed <= 0:
            return None
        previous_angle = body_angle(previous, context.keypoint_confidence_threshold)
        current_angle = body_angle(context.current, context.keypoint_confidence_threshold)
        if previous_angle is None or current_angle is None:
            return None
        speed = (current_angle - previous_angle) / elapsed
        return f"angular_speed={speed:.1f}deg/s" if current_angle >= self.terminal_angle and speed >= self.minimum_speed else None
