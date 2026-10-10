"""Общие неизменяемые контракты для правил анализа позы.

Правила не зависят от ML provider, tracker-а или базы данных. Поэтому их можно
тестировать на последовательности ``PoseObservation`` и добавлять без изменения
``ServerFrameAnalyzer``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Mapping, Sequence


@dataclass(frozen=True)
class Keypoint:
    """Нормализованная keypoint в пикселях исходного JPEG."""

    name: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class PoseObservation:
    """Поза одного track-а в момент времени, передаваемая правилам."""

    captured_at: datetime
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    keypoints: tuple[Keypoint, ...]


@dataclass(frozen=True)
class RuleContext:
    """Единый вход для статических и динамических правил."""

    current: PoseObservation
    history: Sequence[PoseObservation]
    keypoint_confidence_threshold: float
    body_axis_minimum_length_ratio: float = 0.15
    candidate_baseline: PoseObservation | None = None


@dataclass(frozen=True)
class RuleResult:
    """Полный измеримый результат одного правила для одного кадра и track-а."""

    rule: str
    stage: Literal["candidate", "confirmation", "quality"]
    value: float | None
    unit: str
    threshold: float | None
    passed: bool
    margin: float | None
    score: float
    weight: float
    skip_reason: str | None = None
    parameters: Mapping[str, float | int | bool | str] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "rule": self.rule, "stage": self.stage, "value": self.value,
            "unit": self.unit, "threshold": self.threshold, "passed": self.passed,
            "margin": self.margin, "score": self.score, "weight": self.weight,
            "skip_reason": self.skip_reason, "parameters": dict(self.parameters),
        }


def measured_result(*, rule: str, stage: Literal["candidate", "confirmation", "quality"], value: float | None,
                    unit: str, threshold: float | None, weight: float, parameters: Mapping[str, float | int | bool | str],
                    skip_reason: str | None = None) -> RuleResult:
    """Создать единообразный результат; score сохраняет близость к порогу."""
    if value is None:
        return RuleResult(rule, stage, None, unit, threshold, False, None, 0.0, weight, skip_reason, parameters)
    if threshold is None or threshold <= 0:
        return RuleResult(rule, stage, value, unit, threshold, True, None, 1.0, weight, None, parameters)
    margin = (value - threshold) / threshold
    return RuleResult(rule, stage, value, unit, threshold, value >= threshold, margin,
                      max(0.0, min(1.0, value / threshold)), weight, None, parameters)


class PoseRule(ABC):
    """Правило только измеряет признак; решение принимает центральный evaluator."""

    @abstractmethod
    def evaluate(self, context: RuleContext) -> RuleResult: ...
