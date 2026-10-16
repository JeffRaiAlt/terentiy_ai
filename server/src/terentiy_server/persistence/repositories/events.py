"""SQLAlchemy adapter confirmed fall events."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from terentiy_server.application.repositories import FallEventListRecord, FallEventRecord
from terentiy_server.domain.types import FallEventStatus
from terentiy_server.persistence.entities.agents import Agent
from terentiy_server.persistence.entities.events import FallEvent
from terentiy_server.persistence.entities.frames import CapturedFrame


def _event(row: FallEvent) -> FallEventRecord:
    return FallEventRecord(
        id=row.id, agent_id=row.agent_id, frame_id=row.frame_id,
        captured_at=row.captured_at, status=FallEventStatus(row.status), analysis=row.analysis_json,
        clip_media_id=row.clip_media_id, created_at=row.created_at,
    )


class SqlAlchemyEventRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def event(self, event_id: str) -> FallEventRecord | None:
        row = self.session.get(FallEvent, event_id)
        return _event(row) if row else None

    def event_for_frame(self, frame_id: str) -> FallEventRecord | None:
        row = self.session.scalar(select(FallEvent).where(FallEvent.frame_id == frame_id))
        return _event(row) if row else None

    def save_event(self, record: FallEventRecord) -> None:
        self.session.merge(FallEvent(
            id=record.id, agent_id=record.agent_id, frame_id=record.frame_id,
            captured_at=record.captured_at, status=record.status,
            analysis_json=record.analysis, clip_media_id=record.clip_media_id,
            created_at=record.created_at,
        ))
        self.session.flush()

    def household_fall_events(self, household_id: str, agent_id: str | None) -> list[FallEventListRecord]:
        query = select(FallEvent, CapturedFrame).join(Agent, Agent.id == FallEvent.agent_id).where(Agent.household_id == household_id)
        if agent_id:
            query = query.where(FallEvent.agent_id == agent_id)
        rows = self.session.execute(query.where(FallEvent.clip_media_id.is_not(None)).join(CapturedFrame, CapturedFrame.id == FallEvent.frame_id).order_by(FallEvent.captured_at.desc())).all()
        return [FallEventListRecord(
            id=event.id, agent_id=event.agent_id, frame_id=event.frame_id,
            frame_media_id=frame.media_id, captured_at=event.captured_at,
            status=FallEventStatus(event.status), analysis=event.analysis_json,
            clip_media_id=event.clip_media_id, created_at=event.created_at,
        ) for event, frame in rows]
