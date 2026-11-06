"""SQLAlchemy storage for monitoring; camera rows serialize worker and watchdog."""
from copy import deepcopy
from datetime import datetime
from typing import Any

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from terentiy_server.application.monitoring_records import MonitoringEventRecord
from terentiy_server.application.repositories import AgentRecord
from terentiy_server.persistence.entities.agents import Agent
from terentiy_server.persistence.entities.monitoring import CameraMonitoringState, MonitoringAcknowledgement, MonitoringEvent


def _event(row: MonitoringEvent) -> MonitoringEventRecord:
    return MonitoringEventRecord(row.id, row.household_id, row.agent_id, row.camera_id, row.kind, row.triggered_at, row.payload_json)


class SqlAlchemyMonitoringRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def cameras(self) -> list[AgentRecord]:
        return [AgentRecord(r.id, r.household_id, r.name, r.camera_id, r.software_version, r.created_at) for r in self.session.scalars(select(Agent).order_by(Agent.id))]

    def lock_camera(self, agent_id: str) -> None:
        self.session.execute(select(Agent.id).where(Agent.id == agent_id).with_for_update()).scalar_one()

    def camera_state(self, agent_id: str) -> dict[str, Any]:
        row = self.session.get(CameraMonitoringState, agent_id)
        return deepcopy(row.state_json) if row else {}

    def try_lock_camera(self, agent_id: str) -> bool:
        return self.session.scalar(select(Agent.id).where(Agent.id == agent_id).with_for_update(skip_locked=True)) is not None

    def save_camera_state(self, agent_id: str, state: dict[str, Any]) -> None:
        self.session.merge(CameraMonitoringState(agent_id=agent_id, state_json=state))

    def save_event(self, event: MonitoringEventRecord) -> None:
        self.session.add(MonitoringEvent(id=event.id, household_id=event.household_id, agent_id=event.agent_id, camera_id=event.camera_id, kind=event.kind, triggered_at=event.triggered_at, payload_json=event.payload))

    def pending_events(self, household_id: str, mobile_id: str, limit: int) -> list[MonitoringEventRecord]:
        acknowledged = exists().where(MonitoringAcknowledgement.event_id == MonitoringEvent.id, MonitoringAcknowledgement.mobile_id == mobile_id)
        query = select(MonitoringEvent).where(MonitoringEvent.household_id == household_id, ~acknowledged).order_by(MonitoringEvent.triggered_at, MonitoringEvent.id).limit(limit)
        return [_event(row) for row in self.session.scalars(query)]

    def event(self, event_id: str) -> MonitoringEventRecord | None:
        row = self.session.get(MonitoringEvent, event_id)
        return _event(row) if row else None

    def acknowledge(self, event_id: str, mobile_id: str, now: datetime) -> None:
        # Serialize duplicate acknowledgements without a dialect-specific upsert.
        self.session.execute(select(MonitoringEvent.id).where(MonitoringEvent.id == event_id).with_for_update()).scalar_one()
        if self.session.get(MonitoringAcknowledgement, (event_id, mobile_id)) is None:
            self.session.add(MonitoringAcknowledgement(event_id=event_id, mobile_id=mobile_id, acknowledged_at=now))
