"""Polling and idempotent per-device acknowledgement of durable events."""
from typing import Any

from terentiy_server.application.common import ServiceError, parse_uuid, utc_iso, utc_now
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory


class MobileNotificationService:
    def __init__(self, uows: UnitOfWorkFactory) -> None:
        self.uows = uows

    @staticmethod
    def _household(uow: ServerUnitOfWork, mobile_id: str) -> str:
        mobile = uow.identity.mobile(mobile_id)
        if mobile is None:
            raise ServiceError(401, "unauthorized", "Mobile device is not registered")
        return mobile.household_id

    def pending(self, mobile_id: str, limit: int = 100) -> dict[str, Any]:
        if not 1 <= limit <= 500:
            raise ServiceError(422, "invalid_request", "limit must be between 1 and 500")
        with self.uows() as uow:
            events = uow.monitoring.pending_events(self._household(uow, mobile_id), mobile_id, limit)
            return {"items": [{"event_id": event.id, "type": event.kind, "agent_id": event.agent_id, "camera_id": event.camera_id, "triggered_at": utc_iso(event.triggered_at), **event.payload} for event in events]}

    def acknowledge(self, mobile_id: str, event_id: str) -> None:
        event_id = parse_uuid(event_id, "event_id")
        with self.uows() as uow:
            household_id = self._household(uow, mobile_id)
            event = uow.monitoring.event(event_id)
            if event is None or event.household_id != household_id:
                raise ServiceError(404, "event_not_found", "Event was not found")
            uow.monitoring.acknowledge(event_id, mobile_id, utc_now())
