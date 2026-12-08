"""Durable ML-очередь, независимая от SQLAlchemy и ORM-моделей."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import logging
from typing import Any
from uuid import uuid4

from terentiy_server.application.common import utc_iso, utc_now
from terentiy_server.application.repositories import CommandRecord, FallEventRecord, FrameRecord, MlJobRecord
from terentiy_server.application.service_interfaces import FrameMonitoringService, MediaService, MlWorkItem, ZoneFrameService
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory
from terentiy_server.application.monitoring_records import MonitoringEventRecord
from terentiy_server.application.monitoring_interruptions import interrupt_observations
from terentiy_server.config.settings import ClipCommandConfig, WorkerConfig
from terentiy_server.domain.types import AgentCommandStatus, AgentCommandType, FallEventStatus, MlJobStatus

LOGGER = logging.getLogger(__name__)


class SqlAlchemyMlQueueService:
    """Use-case worker-а; транзакцией и хранением владеет Unit of Work."""

    def __init__(self, uows: UnitOfWorkFactory, storage: MediaService, worker: WorkerConfig, clips: ClipCommandConfig, worker_id: str, zone_frames: ZoneFrameService, monitoring: FrameMonitoringService) -> None:
        self.uows, self.storage, self.worker, self.clips, self.worker_id, self.zone_frames = uows, storage, worker, clips, worker_id, zone_frames
        self.monitoring = monitoring

    def claim_next(self) -> MlWorkItem | None:
        with self.uows() as uow:
            while job := uow.jobs.claim_next(self.worker_id, utc_now(), self.worker.stale_job_after_seconds):
                frame = uow.frames.frame(job.frame_id)
                media = uow.frames.media(frame.media_id) if frame else None
                if frame is not None and media is not None:
                    source = media.metadata
                    return MlWorkItem(job.id, frame.id, frame.agent_id, frame.camera_id, frame.captured_at, media.id, media.storage_key, job.attempts, source.get("source_video_name"), source.get("source_video_started_at_seconds"), source.get("source_video_ended_at_seconds"), source.get("source_video_offset_seconds"))
                uow.jobs.save_job(replace(job, status=MlJobStatus.FAILED, error_message="Frame media is missing", completed_at=utc_now()))
                if frame is not None:
                    uow.jobs.release_agent(frame.agent_id, self.worker_id)
        return None

    def complete(self, item: MlWorkItem, analysis: dict[str, Any], *, fall_detected: bool) -> dict[str, str | None]:
        with self.uows() as uow:
            job, frame = self._owned_job(uow, item)
            uow.monitoring.lock_camera(frame.agent_id)
            # Consumers receive the analysis directly; retaining a second copy
            # on the frame is unnecessary after the primary result commits.
            uow.frames.set_frame_analysis(frame.id, {"processing_state": "completed"})
            uow.jobs.save_job(replace(job, status=MlJobStatus.COMPLETED, completed_at=None, error_message=None))
            result = self._fall_event(uow, frame, analysis) if fall_detected else {"event_id": None, "command_id": None}
        LOGGER.info("ML result committed | frame_id=%s | job_id=%s | attempt=%s | event_id=%s | command_id=%s", frame.id, item.job_id, item.attempt, result["event_id"], result["command_id"])
        self._process_zones(frame, analysis)
        self._mark_finished(item, frame.agent_id)
        return result

    def _mark_finished(self, item: MlWorkItem, agent_id: str) -> None:
        try:
            with self.uows() as uow:
                uow.monitoring.lock_camera(agent_id)
                job = uow.jobs.job(item.job_id)
                if job is not None and job.status == MlJobStatus.COMPLETED and job.attempts == item.attempt:
                    uow.jobs.save_job(replace(job, completed_at=utc_now()))
        except Exception:
            LOGGER.exception("Unable to finalize cleanup eligibility | frame_id=%s | job_id=%s", item.frame_id, item.job_id)

    def _process_zones(self, frame: FrameRecord, analysis: dict[str, Any]) -> None:
        try:
            with self.uows() as uow:
                uow.monitoring.lock_camera(frame.agent_id)
                if not uow.jobs.worker_has_lease(frame.agent_id, self.worker_id, utc_now()):
                    LOGGER.warning("Skipping zone processing after lease expiry | frame_id=%s", frame.id)
                    return
                projections = self.monitoring.process(frame, analysis, uow)
                if projections is not None:
                    self.zone_frames.process(frame, analysis, uow.zones, projections)
                    LOGGER.info("Binding processing completed | frame_id=%s", frame.id)
            LOGGER.info("Zone processing committed | frame_id=%s", frame.id)
        except Exception:
            LOGGER.exception("Zone processing failed; ML result and fall are saved | frame_id=%s", frame.id)
            try:
                with self.uows() as uow:
                    interrupt_observations(uow, frame.agent_id, frame.captured_at)
            except Exception:
                LOGGER.exception("Unable to reset zone delays | frame_id=%s", frame.id)

    def analysis_result(self, item: MlWorkItem) -> tuple[dict[str, Any], bool] | None:
        with self.uows() as uow:
            _, frame = self._owned_job(uow, item)
            saved = frame.analysis
            if saved is None or saved.get("checkpoint_type") != "ml_analysis_result":
                return None
            return saved["analysis"], saved["fall_detected"]

    def save_analysis_result(self, item: MlWorkItem, analysis: dict[str, Any], fall_detected: bool) -> None:
        with self.uows() as uow:
            _, frame = self._owned_job(uow, item)
            uow.frames.set_frame_analysis(frame.id, {"checkpoint_type": "ml_analysis_result", "analysis": analysis, "fall_detected": fall_detected})
        LOGGER.info("ML checkpoint committed | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt)

    def _fall_event(self, uow: ServerUnitOfWork, frame: FrameRecord, analysis: dict[str, Any]) -> dict[str, str | None]:
        event = uow.events.event_for_frame(frame.id)
        if event is not None:
            command = uow.commands.command_for_event(event.id)
            return {"event_id": event.id, "command_id": command.id if command else None}
        event_id, now = str(uuid4()), utc_now()
        uow.events.save_event(FallEventRecord(
            id=event_id, agent_id=frame.agent_id, frame_id=frame.id,
            captured_at=frame.captured_at, status=FallEventStatus.CONFIRMED,
            analysis=analysis, clip_media_id=None, created_at=now,
        ))
        agent = uow.agents.agent(frame.agent_id)
        uow.monitoring.save_event(MonitoringEventRecord(event_id, agent.household_id, frame.agent_id, frame.camera_id, "fall", frame.captured_at, {"frame_id": frame.id, "frame_media_id": frame.media_id}))
        command_id = self._clip_command(uow, frame, event_id, now)
        return {"event_id": event_id, "command_id": command_id}

    def _clip_command(self, uow: ServerUnitOfWork, frame: FrameRecord, event_id: str, now: datetime) -> str:
        media = uow.frames.media(frame.media_id)
        if media is None:
            raise RuntimeError(f"Frame media is missing: {frame.media_id}")
        command_id = str(uuid4())
        payload: dict[str, Any] = {"event_id": event_id, "captured_at": utc_iso(frame.captured_at), "before_seconds": self.clips.before_seconds, "after_seconds": self.clips.after_seconds}
        if media.metadata.get("source_video_name"):
            payload.update({key: media.metadata.get(key) for key in ("source_video_name", "source_video_started_at_seconds", "source_video_ended_at_seconds", "source_video_offset_seconds")})
        uow.commands.save_command(CommandRecord(
            id=command_id, agent_id=frame.agent_id, event_id=event_id,
            type=AgentCommandType.UPLOAD_CLIP, payload=payload,
            status=AgentCommandStatus.PENDING, result=None, error_code=None,
            error_message=None, created_at=now, delivered_at=None, acknowledged_at=None,
        ))
        return command_id

    def fail(self, item: MlWorkItem, error: str) -> bool:
        with self.uows() as uow:
            job, frame = self._owned_job_or_none(uow, item)
            if job is None or frame is None:
                return False
            if job.attempts >= self.worker.max_attempts:
                interrupt_observations(uow, frame.agent_id, frame.captured_at)
                job = replace(job, status=MlJobStatus.FAILED, completed_at=utc_now())
            else:
                job = replace(job, status=MlJobStatus.QUEUED)
            uow.jobs.save_job(replace(job, locked_at=None, error_message=error[:4000]))
            return job.status == MlJobStatus.QUEUED

    def abandon(self, item: MlWorkItem) -> None:
        with self.uows() as uow:
            job, frame = self._owned_job_or_none(uow, item)
            if job is None or frame is None:
                return
            uow.jobs.save_job(replace(job, status=MlJobStatus.QUEUED, locked_at=None, error_message="Worker stopped before ML processing completed"))
            uow.jobs.release_agent(frame.agent_id, self.worker_id)

    def read_media(self, item: MlWorkItem) -> bytes:
        LOGGER.info("Frame media reading | frame_id=%s | job_id=%s", item.frame_id, item.job_id)
        content = self.storage.read(item.storage_key)
        LOGGER.info("Frame media read | frame_id=%s | job_id=%s", item.frame_id, item.job_id)
        return content

    def release(self) -> None:
        with self.uows() as uow:
            uow.jobs.release_worker(self.worker_id)

    def _owned_job(self, uow: ServerUnitOfWork, item: MlWorkItem) -> tuple[MlJobRecord, FrameRecord]:
        job, frame = self._owned_job_or_none(uow, item)
        if job is None or frame is None:
            raise RuntimeError(f"ML job lease was lost: {item.job_id}")
        return job, frame

    def _owned_job_or_none(self, uow: ServerUnitOfWork, item: MlWorkItem) -> tuple[MlJobRecord | None, FrameRecord | None]:
        job = uow.jobs.job(item.job_id)
        frame = uow.frames.frame(job.frame_id) if job else None
        if frame is not None:
            uow.monitoring.lock_camera(frame.agent_id)
            job = uow.jobs.job(item.job_id)
        if job is None or frame is None or job.status != MlJobStatus.RUNNING or job.attempts != item.attempt or not uow.jobs.worker_has_lease(frame.agent_id, self.worker_id, utc_now()):
            return None, None
        return job, frame
