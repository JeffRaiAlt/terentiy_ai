"""Retention queries. Reference checks precede deletion under the camera lock."""
from datetime import datetime

from sqlalchemy import and_, delete, exists, func, or_, select, update
from sqlalchemy.orm import Session

from terentiy_server.application.repositories import MediaRecord
from terentiy_server.persistence.entities import AgentMlLease, CapturedFrame, FallEvent, MediaAsset, MlJob, MonitoringEvent, Zone, ZoneBinding, ZoneBindingSession
from terentiy_server.persistence.repositories.frames import _media


class SqlAlchemyCleanupRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    @staticmethod
    def _protected_frame():
        return or_(
            exists().where(MediaAsset.id == CapturedFrame.media_id, or_(MediaAsset.kind != "frame", MediaAsset.event_id.is_not(None), MediaAsset.command_id.is_not(None))),
            exists().where(FallEvent.frame_id == CapturedFrame.id),
            exists().where(or_(Zone.reference_frame_id == CapturedFrame.id, Zone.reference_media_id == CapturedFrame.media_id)),
            exists().where(ZoneBinding.validated_frame_id == CapturedFrame.id),
            exists().where(or_(ZoneBindingSession.last_observation_json["frame_id"].as_string() == CapturedFrame.id, ZoneBindingSession.last_observation_json["media_id"].as_string() == CapturedFrame.media_id)),
            exists().where(or_(MonitoringEvent.payload_json["frame_id"].as_string() == CapturedFrame.id, MonitoringEvent.payload_json["frame_media_id"].as_string() == CapturedFrame.media_id)),
            func.coalesce(and_(CapturedFrame.analysis_json["checkpoint_type"].as_string() == "ml_analysis_result", CapturedFrame.analysis_json["fall_detected"].as_boolean().is_(True)), False),
        )

    def remove_ordinary_frames(self, agent_id: str, camera_id: str, cutoff: datetime, limit: int) -> None:
        latest = select(CapturedFrame.id).where(CapturedFrame.agent_id == agent_id, CapturedFrame.camera_id == camera_id).order_by(CapturedFrame.captured_at.desc(), CapturedFrame.received_at.desc(), CapturedFrame.id.desc()).limit(1).correlate(None).scalar_subquery()
        live_owner = exists().where(AgentMlLease.agent_id == CapturedFrame.agent_id, AgentMlLease.expires_at > cutoff).correlate(CapturedFrame)
        pending_zones = and_(MlJob.completed_at.is_(None), or_(MlJob.status != "completed", live_owner))
        unfinished = exists().where(MlJob.frame_id == CapturedFrame.id, or_(MlJob.status.not_in(("completed", "failed")), pending_zones))
        processed = or_(CapturedFrame.analysis_json.is_not(None), exists().where(MlJob.frame_id == CapturedFrame.id, MlJob.status == "failed"))
        self._discard_finished_analysis(agent_id, camera_id, cutoff, limit, unfinished)
        query = select(CapturedFrame.id).where(CapturedFrame.agent_id == agent_id, CapturedFrame.camera_id == camera_id, CapturedFrame.received_at < cutoff, CapturedFrame.id != latest, ~unfinished, processed, ~self._protected_frame()).order_by(CapturedFrame.received_at, CapturedFrame.id).limit(limit)
        ids = list(self.session.scalars(query))
        if ids:
            self.session.execute(delete(MlJob).where(MlJob.frame_id.in_(ids)))
            self.session.execute(delete(CapturedFrame).where(CapturedFrame.id.in_(ids)))
        # Protected frames no longer need their finished queue entries. Their
        # analysis remains, so they can be collected if their references go away.
        jobs = select(MlJob.id).join(CapturedFrame, CapturedFrame.id == MlJob.frame_id).where(CapturedFrame.agent_id == agent_id, CapturedFrame.camera_id == camera_id, CapturedFrame.received_at < cutoff, CapturedFrame.analysis_json.is_not(None), MlJob.status.in_(("completed", "failed")), MlJob.completed_at.is_not(None)).limit(limit)
        self.session.execute(delete(MlJob).where(MlJob.id.in_(jobs)))

    def _discard_finished_analysis(self, agent_id, camera_id, cutoff, limit, unfinished) -> None:
        # Also minimize retained reference/alarm frames written before this policy.
        candidates = select(CapturedFrame.id).where(
            CapturedFrame.agent_id == agent_id, CapturedFrame.camera_id == camera_id,
            CapturedFrame.received_at < cutoff, ~unfinished,
            CapturedFrame.analysis_json.is_not(None),
            func.coalesce(CapturedFrame.analysis_json["checkpoint_type"].as_string(), "") != "ml_analysis_result",
            func.coalesce(CapturedFrame.analysis_json["processing_state"].as_string(), "") != "completed",
        ).order_by(CapturedFrame.received_at, CapturedFrame.id).limit(limit)
        self.session.execute(update(CapturedFrame).where(CapturedFrame.id.in_(candidates)).values(analysis_json={"processing_state": "completed"}))

    @staticmethod
    def _orphan_media():
        return and_(
            MediaAsset.kind == "frame", MediaAsset.event_id.is_(None), MediaAsset.command_id.is_(None),
            ~exists().where(CapturedFrame.media_id == MediaAsset.id),
            ~exists().where(Zone.reference_media_id == MediaAsset.id),
            ~exists().where(ZoneBindingSession.last_observation_json["media_id"].as_string() == MediaAsset.id),
            ~exists().where(MonitoringEvent.payload_json["frame_media_id"].as_string() == MediaAsset.id),
        )

    def orphan_frame_media(self, agent_id: str, limit: int) -> list[MediaRecord]:
        return [_media(row) for row in self.session.scalars(select(MediaAsset).where(MediaAsset.agent_id == agent_id, self._orphan_media()).order_by(MediaAsset.created_at, MediaAsset.id).limit(limit))]

    def remove_orphan_media(self, media_id: str) -> None:
        self.session.execute(delete(MediaAsset).where(MediaAsset.id == media_id, self._orphan_media()))
