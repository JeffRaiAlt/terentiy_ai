"""Композиция независимых правил обработки pose-результатов."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from terentiy.ml.model import RawPoseDetection


LOGGER = logging.getLogger(__name__)


class PoseRule(Protocol):
    """Одно правило, преобразующее набор pose-кандидатов."""

    def apply(self, people: Sequence[RawPoseDetection]) -> list[RawPoseDetection]: ...


class PoseRuleApplication:
    """Результат применения правил с причинами отбрасывания кандидатов."""

    def __init__(self, people: list[RawPoseDetection], rejected_by_rule: dict[str, int]) -> None:
        self.people = people
        self.rejected_by_rule = rejected_by_rule


class PoseRuleEngine:
    """Последовательно применяет правила вне реализации конкретной модели."""

    def __init__(self, rules: Sequence[PoseRule] = ()) -> None:
        self._rules = tuple(rules)

    def apply(self, people: Sequence[RawPoseDetection]) -> list[RawPoseDetection]:
        """Вернуть pose-кандидаты после всех подключённых правил без диагностических данных."""
        return self.apply_with_diagnostics(people).people

    def apply_with_diagnostics(self, people: Sequence[RawPoseDetection]) -> PoseRuleApplication:
        """Вернуть кандидаты и число отброшенных кандидатов по каждому правилу."""
        processed = list(people)
        rejected_by_rule: dict[str, int] = {}
        for rule in self._rules:
            before_count = len(processed)
            processed = rule.apply(processed)
            rejected = before_count - len(processed)
            if rejected:
                rule_name = type(rule).__name__
                rejected_by_rule[rule_name] = rejected
                LOGGER.debug(
                    "Pose rule rejected candidates | rule=%s | input=%s | output=%s | rejected=%s",
                    rule_name, before_count, len(processed), rejected,
                )
        return PoseRuleApplication(processed, rejected_by_rule)
