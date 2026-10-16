"""SQLAlchemy adapter durable ML jobs and per-agent worker leases."""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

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
        row = self.session.get(MlJob, job_id)
        return _job(row) if row else None

    def job_for_frame(self, frame_id: str) -> MlJobRecord | None:
        row = self.session.scalar(select(MlJob).where(MlJob.frame_id == frame_id))
        return _job(row) if row else None

    def save_job(self, record: MlJobRecord) -> None:
        self.session.merge(MlJob(id=record.id, frame_id=record.frame_id, status=record.status, attempts=record.attempts, locked_at=record.locked_at, error_message=record.error_message, created_at=record.created_at, completed_at=record.completed_at))

    def claim_next(self, worker_id: str, now: datetime, lease_seconds: float) -> MlJobRecord | None:
        cutoff = now - timedelta(seconds=lease_seconds)
        self.session.execute(update(MlJob).where(MlJob.status == MlJobStatus.RUNNING, MlJob.locked_at < cutoff).values(status=MlJobStatus.QUEUED, locked_at=None))
        candidates = self.session.scalars(select(MlJob).join(CapturedFrame, CapturedFrame.id == MlJob.frame_id).where(MlJob.status == MlJobStatus.QUEUED).order_by(CapturedFrame.captured_at, MlJob.created_at).with_for_update(skip_locked=True).limit(32)).all()
        for row in candidates:
            frame = self.session.get(CapturedFrame, row.frame_id)
            if frame is None:
                continue
            self.session.execute(select(Agent.id).where(Agent.id == frame.agent_id).with_for_update()).scalar_one()
            lease = self.session.get(AgentMlLease, frame.agent_id, with_for_update=True)
            if lease is not None and as_utc(lease.expires_at) > now and lease.worker_id != worker_id:
                continue
            expires = now + timedelta(seconds=lease_seconds)
            if lease is None:
                self.session.add(AgentMlLease(agent_id=frame.agent_id, worker_id=worker_id, expires_at=expires, updated_at=now))
            else:
                lease.worker_id, lease.expires_at, lease.updated_at = worker_id, expires, now
            row.status, row.attempts, row.locked_at = MlJobStatus.RUNNING, row.attempts + 1, now
            return _job(row)
        return None

    def worker_has_lease(self, agent_id: str, worker_id: str, now: datetime) -> bool:
        lease = self.session.get(AgentMlLease, agent_id)
        return bool(lease and lease.worker_id == worker_id and as_utc(lease.expires_at) >= now)

    def release_agent(self, agent_id: str, worker_id: str) -> None:
        self.session.execute(delete(AgentMlLease).where(AgentMlLease.agent_id == agent_id, AgentMlLease.worker_id == worker_id))

    def release_worker(self, worker_id: str) -> None:
        self.session.execute(delete(AgentMlLease).where(AgentMlLease.worker_id == worker_id))
