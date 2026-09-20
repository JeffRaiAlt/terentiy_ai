"""Первое интерпретируемое правило: лежащая фигура шире, чем выше."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FallRuleMatch:
    rule: str
    detail: str


class BoundingBoxAspectRatioRule:
    """Срабатывает, когда ширина bbox / высота bbox достигает заданного порога."""

    def __init__(self, minimum_ratio: float) -> None:
        if minimum_ratio <= 0:
            raise ValueError("Fall aspect-ratio threshold must be positive")
        self._minimum_ratio = minimum_ratio

    def evaluate(self, bbox: tuple[float, float, float, float] | None) -> FallRuleMatch | None:
        if bbox is None:
            return None
        x1, y1, x2, y2 = bbox
        height = y2 - y1
        if height <= 0:
            return None
        ratio = (x2 - x1) / height
        if ratio < self._minimum_ratio:
            return None
        return FallRuleMatch(type(self).__name__, f"bbox_aspect_ratio={ratio:.3f} >= {self._minimum_ratio:.3f}")

    def evaluate_candidate(self, observation: object, history: object) -> FallRuleMatch | None:
        """Проверить текущий bbox; история этому быстрому фильтру не нужна."""
        return self.evaluate(observation.detection.bbox_xyxy)
