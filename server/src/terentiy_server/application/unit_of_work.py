"""Граница одной application-транзакции.

Сервисы используют репозитории, принадлежащие одному Unit of Work, и не
управляют SQLAlchemy Session непосредственно.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, Self, runtime_checkable
from terentiy_server.application.monitoring_records import MonitoringRepository
from terentiy_server.application.cleanup_repository import CleanupRepository

from terentiy_server.application.repositories import AgentRepository, CommandRepository, EventRepository, FrameRepository, IdentityRepository, MlJobRepository, ZoneRepository


@runtime_checkable
class ServerUnitOfWork(Protocol):
    identity: IdentityRepository
    agents: AgentRepository
    frames: FrameRepository
    commands: CommandRepository
    events: EventRepository
    zones: ZoneRepository
    jobs: MlJobRepository
    monitoring: MonitoringRepository
    cleanup: CleanupRepository

    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...


UnitOfWorkFactory = Callable[[], ServerUnitOfWork]
