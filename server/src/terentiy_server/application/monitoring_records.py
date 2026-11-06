"""Persistence contracts for monitoring and acknowledged mobile delivery."""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from terentiy_server.application.repositories import AgentRecord


@dataclass(frozen=True)
class MonitoringEventRecord:
    id: str
    household_id: str
    agent_id: str
    camera_id: str
    kind: str
    triggered_at: datetime
    payload: dict[str, Any]


class MonitoringRepository(Protocol):
    def cameras(self) -> list[AgentRecord]: ...
    def lock_camera(self, agent_id: str) -> None: ...
    def camera_state(self, agent_id: str) -> dict[str, Any]: ...
    def save_camera_state(self, agent_id: str, state: dict[str, Any]) -> None: ...
    def save_event(self, event: MonitoringEventRecord) -> None: ...
    def pending_events(self, household_id: str, mobile_id: str, limit: int) -> list[MonitoringEventRecord]: ...
    def event(self, event_id: str) -> MonitoringEventRecord | None: ...
    def acknowledge(self, event_id: str, mobile_id: str, now: datetime) -> None: ...
