"""Полный registry persistence ORM-сущностей.

Импорт этого модуля намеренно загружает все entity до чтения ``Base.metadata``
в Alembic, миграциях и тестах.
"""

from terentiy_server.persistence.entities.agents import Agent, AgentStatus
from terentiy_server.persistence.entities.base import Base
from terentiy_server.persistence.entities.events import AgentCommand, FallEvent
from terentiy_server.persistence.entities.frames import CapturedFrame, MediaAsset
from terentiy_server.persistence.entities.identity import AccessToken, Household, MobileDevice
from terentiy_server.persistence.entities.ml_jobs import AgentMlLease, MlJob
from terentiy_server.persistence.entities.monitoring import CameraMonitoringState, MonitoringAcknowledgement, MonitoringEvent
from terentiy_server.persistence.entities.zones import Zone, ZoneBinding, ZoneBindingSession, ZoneRule

__all__ = [
    "AccessToken", "Agent", "AgentCommand", "AgentMlLease", "AgentStatus", "Base",
    "CapturedFrame", "FallEvent", "Household", "MediaAsset", "MlJob", "MobileDevice",
    "Zone", "ZoneBinding", "ZoneBindingSession", "ZoneRule",
    "CameraMonitoringState", "MonitoringAcknowledgement", "MonitoringEvent",
]
