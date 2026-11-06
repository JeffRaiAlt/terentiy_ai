"""Optional live PostgreSQL tests. Only a unique disposable schema is modified."""
import os
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.schema import CreateSchema, DropSchema

from terentiy_server.application.repositories import AgentRecord, FrameRecord, HouseholdRecord, MediaRecord, MlJobRecord
from terentiy_server.application.common import RetryableDatabaseError
from terentiy_server.config.settings import DatabaseConfig
from terentiy_server.persistence.database import create_database_engine, create_session_factory
from terentiy_server.persistence.entities import Agent, Base, MlJob
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork


@unittest.skipUnless(os.environ.get("TERENTIY_TEST_DATABASE_URL"), "TERENTIY_TEST_DATABASE_URL is not set")
class PostgresLockingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = "codex_locks_" + uuid4().hex
        self.engine = create_database_engine(DatabaseConfig(os.environ["TERENTIY_TEST_DATABASE_URL"], 5, 0, 0.2, 2, 5))
        self.addCleanup(self.engine.dispose)
        with self.engine.begin() as connection:
            connection.execute(CreateSchema(self.schema))
        self.addCleanup(self._drop_schema)
        scoped = self.engine.execution_options(schema_translate_map={None: self.schema})
        Base.metadata.create_all(scoped)
        self.sessions = create_session_factory(scoped)
        self.now = datetime.now(timezone.utc)
        self.agent_id, self.job_id = str(uuid4()), str(uuid4())
        media_id, frame_id = str(uuid4()), str(uuid4())
        with SqlAlchemyUnitOfWork(self.sessions) as uow:
            uow.identity.save_household(HouseholdRecord("test-house", "Test", self.now))
            uow.agents.save_agent(AgentRecord(self.agent_id, "test-house", "Test", "camera", "1", self.now))
            uow.frames.save_media(MediaRecord(media_id, self.agent_id, "frame", "unused", "image/jpeg", 1, "hash", self.now, {}, self.now))
            uow.frames.save_frame(FrameRecord(frame_id, self.agent_id, media_id, "camera", self.now, self.now, 100, 100, None))
            uow.jobs.save_job(MlJobRecord(self.job_id, frame_id, "queued", 0, None, None, self.now, None))

    def _drop_schema(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(DropSchema(self.schema, cascade=True))

    def test_locked_camera_is_skipped_by_queue_and_watchdog(self) -> None:
        with SqlAlchemyUnitOfWork(self.sessions) as owner:
            owner.monitoring.lock_camera(self.agent_id)
            with SqlAlchemyUnitOfWork(self.sessions) as other:
                self.assertFalse(other.monitoring.try_lock_camera(self.agent_id))
                self.assertIsNone(other.jobs.claim_next("worker-2", self.now, 300))
        with SqlAlchemyUnitOfWork(self.sessions) as other:
            self.assertIsNotNone(other.jobs.claim_next("worker-2", self.now, 300))

    def test_api_lock_wait_has_timeout_and_rolls_back(self) -> None:
        with SqlAlchemyUnitOfWork(self.sessions) as owner:
            owner.monitoring.lock_camera(self.agent_id)
            with self.assertRaises(RetryableDatabaseError):
                with SqlAlchemyUnitOfWork(self.sessions) as other:
                    other.monitoring.lock_camera(self.agent_id)
        with SqlAlchemyUnitOfWork(self.sessions) as recovered:
            self.assertTrue(recovered.monitoring.try_lock_camera(self.agent_id))

    def test_cleanup_removes_only_ordinary_old_frame(self) -> None:
        with SqlAlchemyUnitOfWork(self.sessions) as uow:
            job = uow.jobs.job(self.job_id)
            first = uow.frames.frame(job.frame_id)
            uow.frames.set_frame_analysis(first.id, {"people": []})
            uow.jobs.save_job(replace(job, status="completed", completed_at=self.now))
            media_id, frame_id = str(uuid4()), str(uuid4())
            later = self.now + timedelta(seconds=1)
            uow.frames.save_media(MediaRecord(media_id, self.agent_id, "frame", "second", "image/jpeg", 1, "hash", later, {}, later))
            uow.frames.save_frame(FrameRecord(frame_id, self.agent_id, media_id, "camera", later, later, 100, 100, {"people": []}))
        with SqlAlchemyUnitOfWork(self.sessions) as uow:
            uow.monitoring.lock_camera(self.agent_id)
            uow.cleanup.remove_ordinary_frames(self.agent_id, "camera", self.now + timedelta(seconds=120), 200)
        with SqlAlchemyUnitOfWork(self.sessions) as uow:
            self.assertIsNone(uow.frames.frame(first.id))
            self.assertIsNotNone(uow.frames.frame(frame_id))
            self.assertIsNone(uow.jobs.job(self.job_id))
            self.assertEqual([first.media_id], [item.id for item in uow.cleanup.orphan_frame_media(self.agent_id, 200)])

    def test_skipped_job_releases_camera_lock(self) -> None:
        with self.sessions.begin() as legacy:
            legacy.execute(select(MlJob).where(MlJob.id == self.job_id).with_for_update()).scalar_one()
            with SqlAlchemyUnitOfWork(self.sessions) as claimant:
                self.assertIsNone(claimant.jobs.claim_next("worker", self.now, 300))
                with SqlAlchemyUnitOfWork(self.sessions) as watchdog:
                    self.assertTrue(watchdog.monitoring.try_lock_camera(self.agent_id))

    def test_expired_task_is_not_reclaimed_while_completion_holds_camera(self) -> None:
        with SqlAlchemyUnitOfWork(self.sessions) as owner:
            job = owner.jobs.claim_next("worker-1", self.now, 300)
        with SqlAlchemyUnitOfWork(self.sessions) as completion:
            completion.monitoring.lock_camera(self.agent_id)
            with SqlAlchemyUnitOfWork(self.sessions) as claimant:
                self.assertIsNone(claimant.jobs.claim_next("worker-2", self.now + timedelta(seconds=301), 300))
            completion.jobs.save_job(replace(job, status="completed", completed_at=self.now))
        with SqlAlchemyUnitOfWork(self.sessions) as claimant:
            self.assertIsNone(claimant.jobs.claim_next("worker-2", self.now + timedelta(seconds=301), 300))
