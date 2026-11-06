"""SQLAlchemy implementation application Unit of Work."""

from __future__ import annotations

from types import TracebackType

from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.exc import DBAPIError, OperationalError, TimeoutError as PoolTimeout
from terentiy_server.application.common import RetryableDatabaseError
from terentiy_server.persistence.repositories.monitoring import SqlAlchemyMonitoringRepository
from terentiy_server.persistence.repositories.cleanup import SqlAlchemyCleanupRepository

from terentiy_server.persistence.repositories import SqlAlchemyAgentRepository, SqlAlchemyCommandRepository, SqlAlchemyEventRepository, SqlAlchemyFrameRepository, SqlAlchemyIdentityRepository, SqlAlchemyMlJobRepository, SqlAlchemyZoneRepository


class SqlAlchemyUnitOfWork:
    """Одна Session и один commit/rollback для всех repository adapters."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions
        self._session: Session | None = None

    def __enter__(self) -> "SqlAlchemyUnitOfWork":
        if self._session is not None:
            raise RuntimeError("Unit of Work cannot be entered twice")
        self._session = self._sessions()
        self._session.begin()
        self.identity = SqlAlchemyIdentityRepository(self._session)
        self.agents = SqlAlchemyAgentRepository(self._session)
        self.frames = SqlAlchemyFrameRepository(self._session)
        self.commands = SqlAlchemyCommandRepository(self._session)
        self.events = SqlAlchemyEventRepository(self._session)
        self.zones = SqlAlchemyZoneRepository(self._session)
        self.jobs = SqlAlchemyMlJobRepository(self._session)
        self.monitoring = SqlAlchemyMonitoringRepository(self._session)
        self.cleanup = SqlAlchemyCleanupRepository(self._session)
        return self

    def commit(self) -> None:
        self._require_session().commit()

    def rollback(self) -> None:
        self._require_session().rollback()

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        session = self._require_session()
        try:
            if exc_type is None:
                session.commit()
            else:
                session.rollback()
                if self._retryable(exc_value):
                    raise RetryableDatabaseError("Temporary database failure") from exc_value
        except (DBAPIError, PoolTimeout) as error:
            session.rollback()
            if self._retryable(error):
                raise RetryableDatabaseError("Temporary database failure") from error
            raise
        finally:
            session.close()
            self._session = None

    @staticmethod
    def _retryable(error: BaseException | None) -> bool:
        code = getattr(getattr(error, "orig", None), "sqlstate", None)
        return code in {"40001", "40P01", "55P03", "57014"} or isinstance(error, (OperationalError, PoolTimeout))

    def _require_session(self) -> Session:
        if self._session is None:
            raise RuntimeError("Unit of Work is not active")
        return self._session
