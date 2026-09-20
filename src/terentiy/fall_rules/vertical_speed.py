"""Подтверждение fall-кандидата по вертикальной скорости центра таза."""

from collections.abc import Sequence
from .aspect_ratio import FallRuleMatch


class HipCenterVerticalSpeedRule:
    """Ищет быстрое смещение вниз центра двух тазовых keypoints в истории track-а."""

    def __init__(self, minimum_downward_pixels_per_second: float) -> None:
        if minimum_downward_pixels_per_second <= 0:
            raise ValueError("Fall vertical-speed threshold must be positive")
        self._minimum_speed = minimum_downward_pixels_per_second

    def evaluate(self, observations: Sequence[object]) -> FallRuleMatch | None:
        # Для текущего кандидата важна только ближайшая пара: текущий и
        # непосредственно предшествующий observation того же track. Старые
        # движения не должны подтверждать падение спустя минуты или часы.
        if len(observations) < 2:
            return None
        previous, current = observations[-2], observations[-1]
        previous_y = self._hip_center_y(previous)
        current_y = self._hip_center_y(current)
        if previous_y is None or current_y is None:
            return None
        elapsed_seconds = (current.observed_at - previous.observed_at).total_seconds()
        if elapsed_seconds <= 0:
            return None
        # Ось Y изображения направлена вниз, поэтому положительная разница Y
        # означает опускание таза.
        downward_speed = (current_y - previous_y) / elapsed_seconds
        if downward_speed < self._minimum_speed:
            return None
        return FallRuleMatch(
            type(self).__name__,
            f"hip_downward_speed={downward_speed:.1f}px/s >= {self._minimum_speed:.1f}px/s",
        )

    def evaluate_confirmation(self, observation: object, history: Sequence[object]) -> FallRuleMatch | None:
        """Подтвердить уже выделенного кандидата по ближайшей паре observations."""
        return self.evaluate((*history, observation))

    @staticmethod
    def _hip_center_y(observation: object) -> float | None:
        points = {point.name: point for point in observation.detection.keypoints}
        left, right = points.get("left_hip"), points.get("right_hip")
        if left is None or right is None:
            return None
        return (left.y + right.y) / 2
