"""Явные контракты двух стадий локальной детекции падения."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .aspect_ratio import FallRuleMatch


class FallCandidateRule(Protocol):
    """Правило жёлтой стадии: отмечает ситуацию, которую нужно подтвердить."""

    def evaluate_candidate(self, observation: object, history: Sequence[object]) -> FallRuleMatch | None: ...


class FallConfirmationRule(Protocol):
    """Правило красной стадии: подтверждает уже найденного кандидата."""

    def evaluate_confirmation(self, observation: object, history: Sequence[object]) -> FallRuleMatch | None: ...
