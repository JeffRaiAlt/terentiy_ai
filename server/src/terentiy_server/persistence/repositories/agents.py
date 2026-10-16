"""SQLAlchemy adapter agent and agent-status state."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from terentiy_server.application.repositories import AgentRecord
from terentiy_server.persistence.entities.agents import Agent, AgentStatus


class SqlAlchemyAgentRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def agent(self, agent_id: str) -> AgentRecord | None:
        row = self.session.get(Agent, agent_id)
        return AgentRecord(row.id, row.household_id, row.name, row.camera_id, row.software_version, row.created_at) if row else None

    def save_agent(self, record: AgentRecord) -> None:
        self.session.merge(Agent(id=record.id, household_id=record.household_id, name=record.name, camera_id=record.camera_id, software_version=record.software_version, created_at=record.created_at))

    def household_agents(self, household_id: str) -> list[AgentRecord]:
        return [AgentRecord(row.id, row.household_id, row.name, row.camera_id, row.software_version, row.created_at) for row in self.session.scalars(select(Agent).where(Agent.household_id == household_id).order_by(Agent.created_at))]

    def save_status(self, agent_id: str, values: dict[str, Any]) -> None:
        row = self.session.get(AgentStatus, agent_id)
        if row is None:
            self.session.add(AgentStatus(agent_id=agent_id, **values))
        else:
            for name, value in values.items():
                setattr(row, name, value)

    def status(self, agent_id: str) -> dict[str, Any] | None:
        row = self.session.get(AgentStatus, agent_id)
        return None if row is None else {"reported_at": row.reported_at, "agent_online": row.agent_online, "camera_connected": row.camera_connected, "stream_active": row.stream_active, "queue_size": row.queue_size, "software_version": row.software_version, "last_frame_at": row.last_frame_at}
