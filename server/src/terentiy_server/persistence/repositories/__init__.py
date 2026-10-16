"""Независимые SQLAlchemy adapters, сгруппированные по области состояния."""

from terentiy_server.persistence.repositories.agents import SqlAlchemyAgentRepository
from terentiy_server.persistence.repositories.commands import SqlAlchemyCommandRepository
from terentiy_server.persistence.repositories.events import SqlAlchemyEventRepository
from terentiy_server.persistence.repositories.frames import SqlAlchemyFrameRepository
from terentiy_server.persistence.repositories.identity import SqlAlchemyIdentityRepository
from terentiy_server.persistence.repositories.ml_jobs import SqlAlchemyMlJobRepository
from terentiy_server.persistence.repositories.zones import SqlAlchemyZoneRepository

__all__ = [
    "SqlAlchemyAgentRepository", "SqlAlchemyCommandRepository", "SqlAlchemyEventRepository",
    "SqlAlchemyFrameRepository", "SqlAlchemyIdentityRepository", "SqlAlchemyMlJobRepository",
    "SqlAlchemyZoneRepository",
]
