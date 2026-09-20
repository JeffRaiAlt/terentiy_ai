"""Подтверждение падения по скорости наклона центральной оси тела."""

from __future__ import annotations

from collections.abc import Sequence

from .aspect_ratio import FallRuleMatch
from .body_orientation import BodyOrientationAngleRule


class BodyAngularVelocityRule:
    """Подтверждает быстрое приближение оси тела к горизонтальному положению."""

    def __init__(self, minimum_terminal_angle_degrees: float,
                 minimum_angular_speed_degrees_per_second: float) -> None:
        if minimum_terminal_angle_degrees <= 0:
            raise ValueError("Fall angular-velocity terminal-angle threshold must be positive")
        if minimum_angular_speed_degrees_per_second <= 0:
            raise ValueError("Fall angular-velocity threshold must be positive")
        self._terminal_angle = minimum_terminal_angle_degrees
        self._minimum_speed = minimum_angular_speed_degrees_per_second

    def evaluate(self, observations: Sequence[object]) -> FallRuleMatch | None:
        """Сравнить только текущую и предыдущую ось: старые движения не релевантны."""
        if len(observations) < 2:
            return None
        previous, current = observations[-2], observations[-1]
        previous_angle = BodyOrientationAngleRule._angle_degrees(previous)
        current_angle = BodyOrientationAngleRule._angle_degrees(current)
        if previous_angle is None or current_angle is None:
            return None
        elapsed_seconds = (current.observed_at - previous.observed_at).total_seconds()
        if elapsed_seconds <= 0:
            return None
        angular_speed = (current_angle - previous_angle) / elapsed_seconds
        if current_angle < self._terminal_angle or angular_speed < self._minimum_speed:
            return None
        return FallRuleMatch(
            type(self).__name__,
            f"body_angle={current_angle:.1f}deg, angular_speed={angular_speed:.1f}deg/s >= {self._minimum_speed:.1f}deg/s",
        )

    def evaluate_confirmation(self, observation: object, history: Sequence[object]) -> FallRuleMatch | None:
        return self.evaluate((*history, observation))
