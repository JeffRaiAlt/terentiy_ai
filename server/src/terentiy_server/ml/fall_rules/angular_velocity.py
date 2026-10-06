"""Правило подтверждения падения по угловой скорости корпуса."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext


@dataclass(frozen=True)
class AngularVelocityFallRule(PoseRule):
    terminal_angle: float
    measurement_window_seconds: float
    minimum_speed: float

    def evaluate(self, context: RuleContext) -> str | None:
        """Подтвердить горизонтальную позу максимальной скоростью наклона перед ней.

        Терминальный кадр часто уже неподвижен, а наиболее резкое изменение оси
        тела приходится на один из предыдущих кадров. Ищем максимум только среди
        последовательных доступных углов внутри окна: слабые keypoints просто
        пропускаются, а не обнуляют всё правило.
        """
        if len(context.history) < 2:
            return None
        current_angle = body_angle(
            context.current, context.keypoint_confidence_threshold,
            context.body_axis_minimum_length_ratio,
        )
        if current_angle is None or current_angle < self.terminal_angle:
            return None
        window_start = context.current.captured_at - timedelta(seconds=self.measurement_window_seconds)
        angles = [
            (item.captured_at, angle)
            for item in context.history
            if window_start <= item.captured_at <= context.current.captured_at
            if (angle := body_angle(
                item, context.keypoint_confidence_threshold,
                context.body_axis_minimum_length_ratio,
            )) is not None
        ]
        speeds = [
            (current - previous) / (current_at - previous_at).total_seconds()
            for (previous_at, previous), (current_at, current) in zip(angles, angles[1:])
            if (current_at - previous_at).total_seconds() > 0
        ]
        if not speeds:
            return None
        speed = max(speeds)
        return f"angular_speed={speed:.1f}deg/s" if speed >= self.minimum_speed else None
