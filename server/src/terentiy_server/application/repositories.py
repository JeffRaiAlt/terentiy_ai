"""Интерфейсы persistent state, независимые от SQLAlchemy и ORM-моделей.

Application-сервисы оперируют этими immutable записями. Реализации находятся
в persistence-слое и являются единственным местом, где допустим импорт
``persistence.entities``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from terentiy_server.domain.types import AgentCommandStatus, AgentCommandType, FallEventStatus


@dataclass(frozen=True)
class HouseholdRecord:
    id: str
    name: str
    created_at: datetime


@dataclass(frozen=True)
class MobileRecord:
    id: str
    household_id: str
    pin_hash: str
    created_at: datetime


@dataclass(frozen=True)
class TokenRecord:
    token_hash: str
    principal_type: str
    principal_id: str
    created_at: datetime


@dataclass(frozen=True)
class AgentRecord:
    id: str
    household_id: str
    name: str
    camera_id: str
    software_version: str
    created_at: datetime


@dataclass(frozen=True)
class FrameRecord:
    id: str
    agent_id: str
    media_id: str
    camera_id: str
    captured_at: datetime
    received_at: datetime
    width: int
    height: int
    analysis: dict[str, Any] | None


@dataclass(frozen=True)
class MediaRecord:
    id: str
    agent_id: str
    kind: str
    storage_key: str
    content_type: str
    byte_size: int
    sha256: str
    captured_at: datetime | None
    metadata: dict[str, Any]
    created_at: datetime
    event_id: str | None = None
    command_id: str | None = None


@dataclass(frozen=True)
class ZoneRecord:
    id: str
    agent_id: str
    camera_id: str
    name: str
    polygon: list[list[float]]
    reference_frame_id: str
    reference_media_id: str
    state: str
    version: int
    created_at: datetime
    updated_at: datetime
    enabled: bool = False
    revision: int = 1
    enabled_at: datetime | None = None


@dataclass(frozen=True)
class ZoneRuleRecord:
    """Условие тревоги. Без промежутка (``active_from`` is None) действует круглосуточно.

    ``active_from``/``active_to`` — ``HH:MM`` в ``time_zone`` (IANA). Если конец
    раньше начала, промежуток идёт через полночь; начало входит, конец — нет.
    """

    id: str
    zone_id: str
    position: int
    trigger: str
    active_from: str | None
    active_to: str | None
    time_zone: str | None
    hold_seconds: int = 0


@dataclass(frozen=True)
class BindingSessionRecord:
    id: str
    zone_id: str
    zone_version: int
    state: str
    started_at: datetime
    expires_at: datetime
    required_observations: int
    accepted_observations: int
    last_frame_captured_at: datetime | None
    last_observation: dict[str, Any] | None
    saw_frame: bool
    saw_person: bool
    saw_support_point: bool
    binding_id: str | None
    failure_code: str | None
    failure_message: str | None
    finished_at: datetime | None


@dataclass(frozen=True)
class BindingRecord:
    id: str
    zone_id: str
    zone_version: int
    bound_at: datetime
    validated_frame_id: str
    accepted_observations: int
    evaluator_version: str


@dataclass(frozen=True)
class MlJobRecord:
    id: str
    frame_id: str
    status: str
    attempts: int
    locked_at: datetime | None
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None


@dataclass(frozen=True)
class CommandRecord:
    id: str
    agent_id: str
    event_id: str | None
    type: AgentCommandType
    payload: dict[str, Any]
    status: AgentCommandStatus
    result: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    delivered_at: datetime | None
    acknowledged_at: datetime | None


@dataclass(frozen=True)
class FallEventRecord:
    id: str
    agent_id: str
    frame_id: str
    captured_at: datetime
    status: FallEventStatus
    analysis: dict[str, Any]
    clip_media_id: str | None
    created_at: datetime


@dataclass(frozen=True)
class FallEventListRecord:
    id: str
    agent_id: str
    frame_id: str
    frame_media_id: str
    captured_at: datetime
    status: FallEventStatus
    analysis: dict[str, Any]
    clip_media_id: str
    created_at: datetime


class IdentityRepository(Protocol):
    def household(self, household_id: str) -> HouseholdRecord | None: ...
    def save_household(self, record: HouseholdRecord) -> None: ...
    def mobile(self, device_id: str) -> MobileRecord | None: ...
    def save_mobile(self, record: MobileRecord) -> None: ...
    def token(self, token_hash: str) -> TokenRecord | None: ...
    def save_token(self, record: TokenRecord) -> None: ...


class AgentRepository(Protocol):
    def agent(self, agent_id: str) -> AgentRecord | None: ...
    def save_agent(self, record: AgentRecord) -> None: ...
    def household_agents(self, household_id: str) -> list[AgentRecord]: ...
    def save_status(self, agent_id: str, values: dict[str, Any]) -> None: ...
    def status(self, agent_id: str) -> dict[str, Any] | None: ...


class FrameRepository(Protocol):
    def frame(self, frame_id: str) -> FrameRecord | None: ...
    def latest_frame(self, agent_id: str, camera_id: str) -> FrameRecord | None: ...
    def save_media(self, record: MediaRecord) -> None: ...
    def media(self, media_id: str) -> MediaRecord | None: ...
    def media_for_command(self, command_id: str, kind: str) -> MediaRecord | None: ...
    def save_frame(self, record: FrameRecord) -> None: ...
    def set_frame_analysis(self, frame_id: str, analysis: dict[str, Any]) -> None: ...


class CommandRepository(Protocol):
    def pending_commands(self, agent_id: str, limit: int) -> list[CommandRecord]: ...
    def save_command(self, record: CommandRecord) -> None: ...
    def command(self, command_id: str) -> CommandRecord | None: ...
    def command_for_event(self, event_id: str) -> CommandRecord | None: ...


class EventRepository(Protocol):
    def event(self, event_id: str) -> FallEventRecord | None: ...
    def event_for_frame(self, frame_id: str) -> FallEventRecord | None: ...
    def save_event(self, record: FallEventRecord) -> None: ...
    def household_fall_events(self, household_id: str, agent_id: str | None) -> list[FallEventListRecord]: ...


class ZoneRepository(Protocol):
    def zone(self, zone_id: str) -> ZoneRecord | None: ...
    def camera_zones(self, agent_id: str, camera_id: str) -> list[ZoneRecord]: ...
    def save_zone(self, record: ZoneRecord) -> None: ...
    def delete_zone(self, zone_id: str) -> None: ...
    def zone_rules(self, zone_id: str) -> list[ZoneRuleRecord]: ...
    def replace_zone_rules(self, zone_id: str, rules: list[ZoneRuleRecord]) -> None: ...
    def binding_session(self, session_id: str) -> BindingSessionRecord | None: ...
    def active_binding_sessions(self, agent_id: str, camera_id: str) -> list[BindingSessionRecord]: ...
    def zone_active_binding_sessions(self, zone_id: str) -> list[BindingSessionRecord]: ...
    def save_binding_session(self, record: BindingSessionRecord) -> None: ...
    def delete_zone_binding(self, zone_id: str) -> None: ...
    def binding(self, binding_id: str) -> BindingRecord | None: ...
    def save_binding(self, record: BindingRecord) -> None: ...


class MlJobRepository(Protocol):
    def job(self, job_id: str) -> MlJobRecord | None: ...
    def job_for_frame(self, frame_id: str) -> MlJobRecord | None: ...
    def save_job(self, record: MlJobRecord) -> None: ...
    def claim_next(self, worker_id: str, now: datetime, lease_seconds: float) -> MlJobRecord | None: ...
    def worker_has_lease(self, agent_id: str, worker_id: str, now: datetime) -> bool: ...
    def release_agent(self, agent_id: str, worker_id: str) -> None: ...
    def release_worker(self, worker_id: str) -> None: ...
