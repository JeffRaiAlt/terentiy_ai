"""Типизированный отчёт правил одного кадра и его центральный evaluator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Sequence

from terentiy_server.ml.rule_interfaces import PoseObservation, PoseRule, RuleContext, RuleResult


@dataclass(frozen=True)
class TrackFrameReport:
    """Все измерения и состояние решения для одного track-а в одном кадре."""

    track_id: int
    candidate_score: float
    confirmation_score: float
    rule_results: tuple[RuleResult, ...]
    status: str = "not_candidate"
    candidate_started_now: bool = False
    candidate_was_pending: bool = False
    candidate_active: bool = False
    candidate_expires_at: datetime | None = None
    minimum_candidate_score: float | None = None
    minimum_confirmation_score: float | None = None
    confirmation_started_at: datetime | None = None
    confirmation_duration_seconds: float = 0.0
    confirmation_required_duration_seconds: float = 0.0
    confirmation_reset_reason: str | None = None
    confirmation_wait_reason: str | None = None
    confirmation_missing_gap_seconds: float = 0.0
    counterfactual_rule_results: tuple[RuleResult, ...] = ()

    @property
    def candidate_results(self) -> tuple[RuleResult, ...]:
        return tuple(result for result in self.rule_results if result.stage == "candidate")

    @property
    def confirmation_results(self) -> tuple[RuleResult, ...]:
        return tuple(result for result in self.rule_results if result.stage == "confirmation")

    @property
    def quality_results(self) -> tuple[RuleResult, ...]:
        return tuple(result for result in self.rule_results if result.stage == "quality")

    def to_dict(self) -> dict[str, object]:
        expires_at = self.candidate_expires_at
        confirmation_started_at = self.confirmation_started_at
        return {
            "track_id": self.track_id,
            "status": self.status,
            "candidate_score": self.candidate_score,
            "confirmation_score": self.confirmation_score,
            "minimum_candidate_score": self.minimum_candidate_score,
            "minimum_confirmation_score": self.minimum_confirmation_score,
            "confirmation_started_at": (
                confirmation_started_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
                if confirmation_started_at is not None else None
            ),
            "confirmation_duration_seconds": self.confirmation_duration_seconds,
            "confirmation_required_duration_seconds": self.confirmation_required_duration_seconds,
            "confirmation_reset_reason": self.confirmation_reset_reason,
            "confirmation_wait_reason": self.confirmation_wait_reason,
            "confirmation_missing_gap_seconds": self.confirmation_missing_gap_seconds,
            "counterfactual_rule_results": [result.to_dict() for result in self.counterfactual_rule_results],
            "candidate_started_now": self.candidate_started_now,
            "candidate_was_pending": self.candidate_was_pending,
            "candidate_active": self.candidate_active,
            "candidate_expires_at": (
                expires_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
                if expires_at is not None else None
            ),
            "rule_results": [result.to_dict() for result in self.rule_results],
        }


@dataclass(frozen=True)
class FrameReport:
    """Централизованный результат всех правил для всех track-ов кадра."""

    tracks: tuple[TrackFrameReport, ...]

    def to_list(self) -> list[dict[str, object]]:
        return [track.to_dict() for track in self.tracks]


class FrameRuleEvaluator:
    """Единственное место, которое вызывает все правила одного track-а."""

    def __init__(
        self,
        candidate_rules: Sequence[PoseRule],
        confirmation_rules: Sequence[PoseRule],
        keypoint_confidence_threshold: float,
        body_axis_minimum_length_ratio: float,
        quality_rules: Sequence[PoseRule] = (),
    ) -> None:
        self._candidate_rules = tuple(candidate_rules)
        self._confirmation_rules = tuple(confirmation_rules)
        self._keypoint_confidence_threshold = keypoint_confidence_threshold
        self._body_axis_minimum_length_ratio = body_axis_minimum_length_ratio
        self._quality_rules = tuple(quality_rules)

    def evaluate(
        self, current: PoseObservation, history: Sequence[PoseObservation],
        candidate_baseline: PoseObservation | None = None,
    ) -> TrackFrameReport:
        candidate_report = self.evaluate_candidate(current, history)
        confirmation_results = self.evaluate_confirmation(current, history, candidate_baseline)
        return self.complete(candidate_report, confirmation_results)

    def evaluate_candidate(
        self, current: PoseObservation, history: Sequence[PoseObservation],
    ) -> TrackFrameReport:
        context = RuleContext(
            current, history, self._keypoint_confidence_threshold,
            self._body_axis_minimum_length_ratio,
        )
        quality_results = tuple(rule.evaluate(context) for rule in self._quality_rules)
        candidate_results = tuple(rule.evaluate(context) for rule in self._candidate_rules)
        return TrackFrameReport(
            track_id=current.track_id,
            # Нормализованный score показывает близость к порогу в диагностике,
            # но не является частичным голосом. Иначе несколько несработавших
            # правил вместе открывают candidate или подтверждают наклон как падение.
            candidate_score=sum(result.score * result.weight for result in candidate_results if result.passed),
            confirmation_score=0.0,
            rule_results=quality_results + candidate_results,
        )

    def evaluate_confirmation(
        self, current: PoseObservation, history: Sequence[PoseObservation],
        candidate_baseline: PoseObservation | None,
    ) -> tuple[RuleResult, ...]:
        context = RuleContext(
            current, history, self._keypoint_confidence_threshold,
            self._body_axis_minimum_length_ratio, candidate_baseline,
        )
        return tuple(rule.evaluate(context) for rule in self._confirmation_rules)

    @staticmethod
    def complete(
        candidate_report: TrackFrameReport,
        confirmation_results: Sequence[RuleResult],
    ) -> TrackFrameReport:
        results = tuple(confirmation_results)
        return replace(
            candidate_report,
            confirmation_score=sum(result.score * result.weight for result in results if result.passed),
            rule_results=candidate_report.rule_results + results,
        )
