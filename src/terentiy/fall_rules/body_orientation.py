"""Кандидат на падение по последовательному наклону центральной оси тела."""

from collections.abc import Sequence
from math import atan2, degrees

from .aspect_ratio import FallRuleMatch


class BodyOrientationAngleRule:
    """Помечает как candidate переход от вертикальной оси плечи-таз к наклонной."""

    def __init__(self, window_observations: int, minimum_terminal_angle_degrees: float,
                 minimum_total_change_degrees: float, maximum_backward_delta_degrees: float = 8.0) -> None:
        if window_observations < 2:
            raise ValueError("Body-orientation window must contain at least two observations")
        self._window = window_observations
        self._terminal = minimum_terminal_angle_degrees
        self._total_change = minimum_total_change_degrees
        self._maximum_backward = maximum_backward_delta_degrees

    def evaluate(self, observations: Sequence[object]) -> FallRuleMatch | None:
        angles = [self._angle_degrees(item) for item in observations[-self._window:]]
        valid = [angle for angle in angles if angle is not None]
        if len(valid) < 2:
            return None
        terminal_angle = valid[-1]
        total_change = terminal_angle - valid[0]
        # Небольшой обратный шаг допускает дрожание keypoints, но ось в целом
        # должна последовательно ложиться, а не просто оказаться наклонной.
        is_consistently_tilting = all(
            current - previous >= -self._maximum_backward
            for previous, current in zip(valid, valid[1:])
        )
        if (terminal_angle < self._terminal or total_change < self._total_change
                or not is_consistently_tilting):
            return None
        return FallRuleMatch(
            type(self).__name__,
            f"body_angle={terminal_angle:.1f}deg, change={total_change:.1f}deg, samples={len(valid)}",
        )

    def evaluate_candidate(self, observation: object, history: Sequence[object]) -> FallRuleMatch | None:
        """Оценить наклон на окне истории, заканчивающемся текущим observation."""
        return self.evaluate((*history, observation))

    @staticmethod
    def _angle_degrees(observation: object) -> float | None:
        points = {point.name: point for point in observation.detection.keypoints}
        shoulders = [points[name] for name in ("left_shoulder", "right_shoulder") if name in points]
        hips = [points[name] for name in ("left_hip", "right_hip") if name in points]
        if not shoulders or not hips:
            return None
        shoulder_x = sum(point.x for point in shoulders) / len(shoulders)
        shoulder_y = sum(point.y for point in shoulders) / len(shoulders)
        hip_x = sum(point.x for point in hips) / len(hips)
        hip_y = sum(point.y for point in hips) / len(hips)
        # 0° — вертикально, 90° — горизонтально; направление (влево/вправо) не важно.
        return abs(degrees(atan2(hip_x - shoulder_x, hip_y - shoulder_y)))
