"""SQLAlchemy adapter commands delivered to edge agents."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from terentiy_server.application.repositories import CommandRecord
from terentiy_server.domain.types import AgentCommandStatus, AgentCommandType
from terentiy_server.persistence.entities.events import AgentCommand


def _command(row: AgentCommand) -> CommandRecord:
    return CommandRecord(
        id=row.id, agent_id=row.agent_id, event_id=row.event_id,
        type=AgentCommandType(row.type), payload=row.payload_json,
        status=AgentCommandStatus(row.status), result=row.result_json,
        error_code=row.error_code, error_message=row.error_message,
        created_at=row.created_at, delivered_at=row.delivered_at,
        acknowledged_at=row.acknowledged_at,
    )


class SqlAlchemyCommandRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def pending_commands(self, agent_id: str, limit: int) -> list[CommandRecord]:
        rows = self.session.scalars(select(AgentCommand).where(AgentCommand.agent_id == agent_id, AgentCommand.status.in_((AgentCommandStatus.PENDING, AgentCommandStatus.DELIVERED))).order_by(AgentCommand.created_at).limit(limit).with_for_update()).all()
        return [_command(row) for row in rows]

    def save_command(self, record: CommandRecord) -> None:
        self.session.merge(AgentCommand(
            id=record.id, agent_id=record.agent_id, event_id=record.event_id,
            type=record.type, payload_json=record.payload, status=record.status,
            result_json=record.result, error_code=record.error_code,
            error_message=record.error_message, created_at=record.created_at,
            delivered_at=record.delivered_at, acknowledged_at=record.acknowledged_at,
        ))

    def command(self, command_id: str) -> CommandRecord | None:
        row = self.session.get(AgentCommand, command_id)
        return _command(row) if row else None

    def command_for_event(self, event_id: str) -> CommandRecord | None:
        row = self.session.scalar(select(AgentCommand).where(AgentCommand.event_id == event_id))
        return _command(row) if row else None
