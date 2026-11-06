from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.exc import DBAPIError
from terentiy_server.application.common import RetryableDatabaseError

from terentiy_server.application.repositories import HouseholdRecord, MobileRecord
from terentiy_server.application.unit_of_work import ServerUnitOfWork
from terentiy_server.persistence.database import create_session_factory
from terentiy_server.persistence.entities import Base, Household, MobileDevice
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork


class UnitOfWorkTests(unittest.TestCase):
    def test_deadlock_is_rolled_back_and_reported_as_retryable(self) -> None:
        class Deadlock(Exception):
            sqlstate = "40P01"

        with self.assertRaises(RetryableDatabaseError):
            with SqlAlchemyUnitOfWork(self.sessions) as uow:
                uow.identity.save_household(HouseholdRecord("rolled-back", "Test", datetime.now(timezone.utc)))
                raise DBAPIError("statement", {}, Deadlock())
        with self.sessions() as session:
            self.assertIsNone(session.get(Household, "rolled-back"))

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite+pysqlite:///{Path(self.temporary.name) / 'uow.db'}")
        Base.metadata.create_all(self.engine)
        self.sessions = create_session_factory(self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()
        self.temporary.cleanup()

    def test_commits_all_repositories_as_one_transaction(self) -> None:
        now = datetime.now(timezone.utc)
        with SqlAlchemyUnitOfWork(self.sessions) as uow:
            uow.identity.save_household(HouseholdRecord("house-1", "Home", now))
            uow.identity.save_mobile(MobileRecord("phone-1", "house-1", "hash", now))
        with self.sessions() as session:
            self.assertIsNotNone(session.get(Household, "house-1"))
            self.assertIsNotNone(session.get(MobileDevice, "phone-1"))

    def test_rolls_back_when_scope_fails(self) -> None:
        now = datetime.now(timezone.utc)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with SqlAlchemyUnitOfWork(self.sessions) as uow:
                uow.identity.save_household(HouseholdRecord("house-2", "Home", now))
                raise RuntimeError("stop")
        with self.sessions() as session:
            self.assertIsNone(session.get(Household, "house-2"))

    def test_sqlalchemy_adapter_implements_application_contract(self) -> None:
        with SqlAlchemyUnitOfWork(self.sessions) as uow:
            self.assertIsInstance(uow, ServerUnitOfWork)
