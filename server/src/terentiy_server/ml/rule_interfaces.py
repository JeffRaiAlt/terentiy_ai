"""Общие неизменяемые контракты для правил анализа позы.

Правила не зависят от ML provider, tracker-а или базы данных. Поэтому их можно
тестировать на последовательности ``PoseObservation`` и добавлять без изменения
``ServerFrameAnalyzer``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence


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


class PoseRule(ABC):
    """Общий интерфейс одного объяснимого голоса правила.

    ``evaluate`` возвращает строку для diagnostics либо ``None``. Формат строки
    остаётся частью публичного ``analysis_json`` и потому задаётся самим правилом.
    """

    @abstractmethod
    def evaluate(self, context: RuleContext) -> str | None: ...
