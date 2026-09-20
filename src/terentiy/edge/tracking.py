"""Локальные observations pose-tracking без привязки к конкретному pose provider-у."""

from __future__ import annotations

import json
import logging
import tomllib
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from terentiy.edge.pose import PoseDetection, PoseDetectionResult
from terentiy.fall_rules import (
    BodyAngularVelocityRule,
    BodyOrientationAngleRule,
    BoundingBoxAspectRatioRule,
    FallCandidateRule,
    FallConfirmationRule,
    HipCenterVerticalSpeedRule,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoseAnalysisResult:
    """Результат локальной проверки, который позже сможет формировать backend."""

    fall_detected: bool
    status: str
    history_size: int
    rule: str | None = None
    detail: str | None = None
    triggered_rules: tuple[str, ...] = ()
    candidate_votes: int = 0
    candidate_votes_required: int = 1
    confirmation_votes: int = 0
    confirmation_votes_required: int = 1


@dataclass(frozen=True)
class PoseObservation:
    """Одна pose одного track_id; сериализуется в JSONL без изображения кадра."""

    observed_at: datetime
    camera_id: str
    session_id: str
    sequence_number: int
    track_id: int | None
    frame_width: int
    frame_height: int
    detection: PoseDetection
    model_name: str
    model_version: str
    analysis: PoseAnalysisResult

    def to_dict(self) -> dict[str, object]:
        """Вернуть стабильный JSON-совместимый контракт будущего server ingestion."""
        detection = self.detection
        return {
            "observed_at": self.observed_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "camera_id": self.camera_id,
            "session_id": self.session_id,
            "sequence_number": self.sequence_number,
            "track_id": self.track_id,
            "frame": {"width": self.frame_width, "height": self.frame_height},
            "bbox_xyxy": list(detection.bbox_xyxy) if detection.bbox_xyxy is not None else None,
            "pose_confidence": detection.confidence,
            "keypoints": [asdict(point) for point in detection.keypoints],
            "model": {"name": self.model_name, "version": self.model_version},
            "analysis": asdict(self.analysis),
        }


class TrackObservationRepository(Protocol):
    """Хранилище недавних observations, доступное analyzer-у по ID трека."""

    def recent_for(self, session_id: str, track_id: int) -> Sequence[PoseObservation]: ...

    def append(self, observation: PoseObservation) -> None: ...

    def clear_session(self, session_id: str) -> None: ...


class InMemoryTrackObservationRepository:
    """Ограниченная по времени история для оперативного анализа на edge-устройстве."""

    def __init__(self, history_seconds: float) -> None:
        if history_seconds <= 0:
            raise ValueError("Tracking history seconds must be positive")
        self._history_window = timedelta(seconds=history_seconds)
        self._observations: dict[tuple[str, int], deque[PoseObservation]] = defaultdict(deque)

    def recent_for(self, session_id: str, track_id: int) -> Sequence[PoseObservation]:
        return tuple(self._observations[(session_id, track_id)])

    def append(self, observation: PoseObservation) -> None:
        cutoff = observation.observed_at - self._history_window
        # Не оставлять в памяти бесконечное число завершённых track-линий.
        for key, history in list(self._observations.items()):
            while history and history[0].observed_at < cutoff:
                history.popleft()
            if not history:
                del self._observations[key]
        if observation.track_id is None:
            return
        history = self._observations[(observation.session_id, observation.track_id)]
        history.append(observation)

    def clear_session(self, session_id: str) -> None:
        for key in [key for key in self._observations if key[0] == session_id]:
            del self._observations[key]


class PoseAnomalyAnalyzer(Protocol):
    """Инкапсулирует доступ к истории: agent передаёт только новое observation."""

    def analyze(self, observation: PoseObservation) -> PoseAnalysisResult: ...


class LocalFallAnalyzer:
    """Две независимые стадии: жёлтые candidate-правила и красные confirm-правила."""

    def __init__(self, repository: TrackObservationRepository, rules_path: Path | None = None) -> None:
        self._repository = repository
        (self._candidate_rules, self._confirmation_rules, self._minimum_candidate_votes,
         self._minimum_confirmation_votes) = self._create_rules(rules_path) if rules_path is not None else ((), (), 1, 1)

    @staticmethod
    def _create_rules(
        rules_path: Path,
    ) -> tuple[tuple[FallCandidateRule, ...], tuple[FallConfirmationRule, ...], int, int]:
        """Создать правила из отдельной конфигурации, не раскрывая их app-композиции."""
        if not rules_path.is_file():
            LOGGER.warning("Fall rules configuration is absent | path=%s", rules_path)
            return (), (), 1, 1
        with rules_path.open("rb") as stream:
            data = tomllib.load(stream)
        aspect = data.get("aspect_ratio", {})
        vertical = data.get("vertical_speed", {})
        orientation = data.get("body_orientation", {})
        angular = data.get("angular_velocity", {})
        voting = data.get("voting", {})
        candidate_rules: list[FallCandidateRule] = []
        confirmation_rules: list[FallConfirmationRule] = []
        if aspect.get("enabled", False):
            candidate_rules.append(BoundingBoxAspectRatioRule(float(aspect.get("minimum_ratio", 1.2))))
        if orientation.get("enabled", False):
            candidate_rules.append(BodyOrientationAngleRule(
            int(orientation.get("window_observations", 4)),
            float(orientation.get("minimum_terminal_angle_degrees", 55)),
            float(orientation.get("minimum_total_change_degrees", 25)),
            float(orientation.get("maximum_backward_delta_degrees", 8)),
            ))
        if vertical.get("enabled", False):
            confirmation_rules.append(HipCenterVerticalSpeedRule(
                float(vertical.get("minimum_downward_pixels_per_second", 100)),
            ))
        if angular.get("enabled", False):
            confirmation_rules.append(BodyAngularVelocityRule(
                float(angular.get("minimum_terminal_angle_degrees", 55)),
                float(angular.get("minimum_angular_speed_degrees_per_second", 60)),
            ))
        minimum_candidate_votes = int(voting.get("minimum_candidate_votes", 1))
        minimum_confirmation_votes = int(voting.get("minimum_confirmation_votes", 1))
        if minimum_candidate_votes <= 0 or minimum_confirmation_votes <= 0:
            raise ValueError("Fall voting thresholds must be positive")
        return tuple(candidate_rules), tuple(confirmation_rules), minimum_candidate_votes, minimum_confirmation_votes

    def analyze(self, observation: PoseObservation) -> PoseAnalysisResult:
        if observation.track_id is None:
            return PoseAnalysisResult(False, "not_candidate", 0)
        history = self._repository.recent_for(observation.session_id, observation.track_id)
        candidate_matches = [
            match for rule in self._candidate_rules
            if (match := rule.evaluate_candidate(observation, history)) is not None
        ]
        candidate_votes = len(candidate_matches)
        if candidate_votes < self._minimum_candidate_votes:
            LOGGER.debug(
                "Fall candidate voting did not pass | track_id=%s | votes=%s/%s",
                observation.track_id, candidate_votes, self._minimum_candidate_votes,
            )
            return PoseAnalysisResult(
                False, "not_candidate", len(history), candidate_votes=candidate_votes,
                candidate_votes_required=self._minimum_candidate_votes,
                confirmation_votes_required=self._minimum_confirmation_votes,
            )
        for match in candidate_matches:
            LOGGER.info("Fall candidate detected | track_id=%s | rule=%s | %s", observation.track_id, match.rule, match.detail)
        triggered = tuple(f"{match.rule}: {match.detail}" for match in candidate_matches)
        primary_match = candidate_matches[0]
        confirmation_matches = [
            match for rule in self._confirmation_rules
            if (match := rule.evaluate_confirmation(observation, history)) is not None
        ]
        confirmation_votes = len(confirmation_matches)
        LOGGER.info(
            "Fall voting | track_id=%s | candidate_votes=%s/%s | confirmation_votes=%s/%s",
            observation.track_id, candidate_votes, self._minimum_candidate_votes,
            confirmation_votes, self._minimum_confirmation_votes,
        )
        if confirmation_votes < self._minimum_confirmation_votes:
            return PoseAnalysisResult(
                False, "candidate", len(history), primary_match.rule, primary_match.detail, triggered,
                candidate_votes, self._minimum_candidate_votes,
                confirmation_votes, self._minimum_confirmation_votes,
            )
        for match in confirmation_matches:
            LOGGER.info("Fall confirmed by rule | track_id=%s | rule=%s | %s", observation.track_id, match.rule, match.detail)
        primary_confirmation = confirmation_matches[0]
        confirmed_triggered = triggered + tuple(
            f"{match.rule}: {match.detail}" for match in confirmation_matches
        )
        return PoseAnalysisResult(
            True, "fall_confirmed", len(history), primary_confirmation.rule, primary_confirmation.detail,
            confirmed_triggered, candidate_votes, self._minimum_candidate_votes,
            confirmation_votes, self._minimum_confirmation_votes,
        )


class TrackingSink(Protocol):
    """Append-only приемник observations; позднее его заменит server client."""

    def append(self, observation: PoseObservation) -> None: ...


class JsonlTrackingSink:
    """Сохраняет полный поток pose observations в файл одной camera session."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def append(self, observation: PoseObservation) -> None:
        directory = self._directory / observation.observed_at.astimezone(timezone.utc).strftime("%Y-%m-%d")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{observation.session_id}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(observation.to_dict(), ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")


class PoseObservationFactory:
    """Создаёт observations и владеет только счётчиком и идентификатором сессии."""

    def __init__(self, camera_id: str) -> None:
        self._camera_id = camera_id
        self._session_id = uuid4().hex
        self._sequence_number = 0

    @property
    def session_id(self) -> str:
        return self._session_id

    def create(
        self, captured_at: datetime, frame: object, result: PoseDetectionResult,
    ) -> list[PoseObservation]:
        """Создать черновые observations всех людей pose-кадра без побочных эффектов."""
        height, width = frame.shape[:2]
        observations: list[PoseObservation] = []
        for detection in result.people:
            self._sequence_number += 1
            draft = PoseObservation(
                observed_at=captured_at, camera_id=self._camera_id, session_id=self._session_id,
                sequence_number=self._sequence_number, track_id=detection.track_id,
                frame_width=width, frame_height=height, detection=detection,
                model_name=result.model_name, model_version=result.model_version,
                analysis=PoseAnalysisResult(False, "pending", 0),
            )
            observations.append(draft)
        return observations

    def start_new_session(self) -> str:
        """Открыть новую tracker-сессию и вернуть ID прежней для очистки repository."""
        previous_session_id = self._session_id
        self._session_id = uuid4().hex
        self._sequence_number = 0
        return previous_session_id


@dataclass(frozen=True)
class PoseTrackingComponents:
    """Независимые детали tracking-пайплайна, которыми явно управляет EdgeAgent."""

    observations: PoseObservationFactory
    repository: TrackObservationRepository
    analyzer: PoseAnomalyAnalyzer
    sink: TrackingSink
