"""Подтверждение fall-кандидата по вертикальной скорости центра таза."""

from __future__ import annotations

from dataclasses import dataclass

from terentiy_server.ml.rule_interfaces import PoseObservation, PoseRule, RuleContext


def _hip_center(observation: PoseObservation, confidence_threshold: float) -> float | None:
    """Вернуть центр двух hips; одна точка не является достаточным доказательством."""
    points = {point.name: point for point in observation.keypoints if point.confidence >= confidence_threshold}
    left, right = points.get("left_hip"), points.get("right_hip")
    if left is None or right is None:
        return None
    return (left.y + right.y) / 2


@dataclass(frozen=True)
class HipDownwardSpeedFallRule(PoseRule):
    minimum_speed: float
    comparison_interval_seconds: float
    comparison_tolerance_seconds: float

    def evaluate(self, context: RuleContext) -> str | None:
        """Сравнить текущую позу с позой примерно через один старый pose-интервал.

        До переноса pose выполнялась примерно раз в 0.5 s, и ``vertical_speed``
        сравнивала две соседние observations. После увеличения частоты upload
        соседняя observation может быть уже после быстрого опускания таза: на
        терминальном горизонтальном кадре скорость получится нулевой или
        отрицательной, хотя падение только что произошло. Поэтому выбираем
        observation около ``comparison_interval_seconds`` назад, но только в
        заданном допуске. При текущей частоте 0.25 s это обычно кадр через один,
        а при старой 0.5 s — всё та же непосредственная предыдущая observation.
        """
        if len(context.history) < 2:
            return None
        candidates = [
            ((context.current.captured_at - item.captured_at).total_seconds(), item)
            for item in context.history[:-1]
        ]
        candidates = [item for item in candidates if item[0] > 0]
        if not candidates:
            return None
        elapsed, previous = min(candidates, key=lambda item: abs(item[0] - self.comparison_interval_seconds))
        if abs(elapsed - self.comparison_interval_seconds) > self.comparison_tolerance_seconds:
            return None
        previous_hip = _hip_center(previous, context.keypoint_confidence_threshold)
        current_hip = _hip_center(context.current, context.keypoint_confidence_threshold)
        if previous_hip is None or current_hip is None:
            return None
        speed = (current_hip - previous_hip) / elapsed
        if speed < self.minimum_speed:
            return None
        return f"hip_downward_speed={speed:.1f}px/s >= {self.minimum_speed:.1f}px/s"
