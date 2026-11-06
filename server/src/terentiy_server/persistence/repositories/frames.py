"""SQLAlchemy adapter frame and immutable media state."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from terentiy_server.application.repositories import FrameRecord, MediaRecord
from terentiy_server.persistence.entities.frames import CapturedFrame, MediaAsset


def _frame(row: CapturedFrame) -> FrameRecord:
    return FrameRecord(row.id, row.agent_id, row.media_id, row.camera_id, row.captured_at, row.received_at, row.width, row.height, row.analysis_json)


def _media(row: MediaAsset) -> MediaRecord:
    return MediaRecord(row.id, row.agent_id, row.kind, row.storage_key, row.content_type, row.byte_size, row.sha256, row.captured_at, row.metadata_json, row.created_at, row.event_id, row.command_id)


class SqlAlchemyFrameRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def frame(self, frame_id: str) -> FrameRecord | None:
        row = self.session.get(CapturedFrame, frame_id)
        return _frame(row) if row else None

    def latest_frame(self, agent_id: str, camera_id: str) -> FrameRecord | None:
        row = self.session.scalar(select(CapturedFrame).where(CapturedFrame.agent_id == agent_id, CapturedFrame.camera_id == camera_id).order_by(CapturedFrame.captured_at.desc(), CapturedFrame.received_at.desc(), CapturedFrame.id.desc()).limit(1))
        return _frame(row) if row else None

    def save_media(self, record: MediaRecord) -> None:
        self.session.merge(MediaAsset(id=record.id, agent_id=record.agent_id, event_id=record.event_id, command_id=record.command_id, kind=record.kind, storage_key=record.storage_key, content_type=record.content_type, byte_size=record.byte_size, sha256=record.sha256, captured_at=record.captured_at, metadata_json=record.metadata, created_at=record.created_at))

    def media(self, media_id: str) -> MediaRecord | None:
        row = self.session.get(MediaAsset, media_id)
        return _media(row) if row else None

    def media_for_command(self, command_id: str, kind: str) -> MediaRecord | None:
        row = self.session.scalar(select(MediaAsset).where(MediaAsset.command_id == command_id, MediaAsset.kind == kind))
        return _media(row) if row else None

    def save_frame(self, record: FrameRecord) -> None:
        self.session.merge(CapturedFrame(id=record.id, agent_id=record.agent_id, media_id=record.media_id, camera_id=record.camera_id, captured_at=record.captured_at, received_at=record.received_at, width=record.width, height=record.height, analysis_json=record.analysis))

    def set_frame_analysis(self, frame_id: str, analysis: dict[str, Any]) -> None:
        row = self.session.get(CapturedFrame, frame_id)
        if row is not None:
            row.analysis_json = analysis
