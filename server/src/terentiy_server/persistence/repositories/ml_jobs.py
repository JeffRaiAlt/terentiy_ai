"""SQLAlchemy adapter durable ML jobs and per-agent worker leases."""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from terentiy_server.application.repositories import MlJobRecord
from terentiy_server.domain.types import MlJobStatus
from terentiy_server.persistence.entities.agents import Agent
from terentiy_server.persistence.entities.frames import CapturedFrame
from terentiy_server.persistence.entities.ml_jobs import AgentMlLease, MlJob
from terentiy_server.persistence.repositories._time import as_utc


def _job(row: MlJob) -> MlJobRecord:
    return MlJobRecord(row.id, row.frame_id, row.status, row.attempts, row.locked_at, row.error_message, row.created_at, row.completed_at)


class SqlAlchemyMlJobRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def job(self, job_id: str) -> MlJobRecord | None:
        row = self.session.get(MlJob, job_id, populate_existing=True)
        return _job(row) if row else None

    def job_for_frame(self, frame_id: str) -> MlJobRecord | None:
        row = self.session.scalar(select(MlJob).where(MlJob.frame_id == frame_id))
        return _job(row) if row else None

    def save_job(self, record: MlJobRecord) -> None:
        self.session.merge(MlJob(id=record.id, frame_id=record.frame_id, status=record.status, attempts=record.attempts, locked_at=record.locked_at, error_message=record.error_message, created_at=record.created_at, completed_at=record.completed_at))

    def claim_next(self, worker_id: str, now: datetime, lease_seconds: float) -> MlJobRecord | None:
        cutoff = now - timedelta(seconds=lease_seconds)
        eligible = or_(MlJob.status == MlJobStatus.QUEUED, (MlJob.status == MlJobStatus.RUNNING) & or_(MlJob.locked_at < cutoff, MlJob.locked_at.is_(None)))
        candidates = self.session.scalars(select(CapturedFrame.agent_id).join(MlJob, MlJob.frame_id == CapturedFrame.id).where(eligible).group_by(CapturedFrame.agent_id).order_by(func.min(CapturedFrame.captured_at), CapturedFrame.agent_id)).all()
        for agent_id in candidates:
            with self.session.begin_nested() as attempt:
                job = self._claim_camera(agent_id, worker_id, now, lease_seconds, eligible)
                if job is not None:
                    return job
                # Skipped cameras retain no locks until transaction completion.
                attempt.rollback()
        return None

    def _claim_camera(self, agent_id: str, worker_id: str, now: datetime, lease_seconds: float, eligible: ColumnElement[bool]) -> MlJobRecord | None:
        camera = self.session.scalar(select(Agent.id).where(Agent.id == agent_id).with_for_update(skip_locked=True))
        if camera is None:
            return None
        lease = self.session.get(AgentMlLease, agent_id, with_for_update=True, populate_existing=True)
        if lease is not None and as_utc(lease.expires_at) > now and lease.worker_id != worker_id:
            return None
        running = self.session.scalar(select(MlJob.id).join(CapturedFrame, CapturedFrame.id == MlJob.frame_id).where(CapturedFrame.agent_id == agent_id, MlJob.status == MlJobStatus.RUNNING, MlJob.locked_at >= now - timedelta(seconds=lease_seconds)).limit(1))
        if running is not None:
            return None
        row = self.session.scalar(select(MlJob).join(CapturedFrame, CapturedFrame.id == MlJob.frame_id).where(CapturedFrame.agent_id == agent_id, eligible).order_by(CapturedFrame.captured_at, MlJob.created_at).with_for_update(of=MlJob, skip_locked=True).limit(1))
        if row is None:
            return None
        expires = now + timedelta(seconds=lease_seconds)
        if lease is None:
            self.session.add(AgentMlLease(agent_id=agent_id, worker_id=worker_id, expires_at=expires, updated_at=now))
        else:
            lease.worker_id, lease.expires_at, lease.updated_at = worker_id, expires, now
        row.status, row.attempts, row.locked_at = MlJobStatus.RUNNING, row.attempts + 1, now
        return _job(row)

    def worker_has_lease(self, agent_id: str, worker_id: str, now: datetime) -> bool:
        lease = self.session.get(AgentMlLease, agent_id, populate_existing=True)
        return bool(lease and lease.worker_id == worker_id and as_utc(lease.expires_at) >= now)

    def release_agent(self, agent_id: str, worker_id: str) -> None:
        self.session.execute(delete(AgentMlLease).where(AgentMlLease.agent_id == agent_id, AgentMlLease.worker_id == worker_id))

    def release_worker(self, worker_id: str) -> None:
        self.session.execute(delete(AgentMlLease).where(AgentMlLease.worker_id == worker_id))
