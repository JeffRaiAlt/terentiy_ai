"""Mobile read use-cases через repositories и Unit of Work."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from terentiy_server.application.common import ServiceError, as_utc, utc_iso, utc_now
from terentiy_server.application.service_interfaces import MediaService
from terentiy_server.application.zone_view import READY, zone_view_record
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory
from terentiy_server.config.settings import HttpConfig


class SqlAlchemyMobileService:
    def __init__(self, uows: UnitOfWorkFactory, storage: MediaService, http: HttpConfig) -> None: self.uows, self.storage, self.http = uows, storage, http
    def _household(self, uow: ServerUnitOfWork, mobile_id: str) -> str:
        mobile = uow.identity.mobile(mobile_id)
        if mobile is None: raise ServiceError(401, "unauthorized", "Mobile device is not registered")
        return mobile.household_id
    def list_agents(self, mobile_id: str) -> dict[str, list[dict[str, Any]]]:
        with self.uows() as uow:
            now, household = utc_now(), self._household(uow, mobile_id); items = []
            for agent in uow.agents.household_agents(household):
                status = uow.agents.status(agent.id); reported_at = status["reported_at"] if status else None
                online = bool(status and status["agent_online"] and reported_at and now - as_utc(reported_at) <= timedelta(seconds=self.http.agent_offline_after_seconds))
                items.append({"agent_id": agent.id, "name": agent.name, "camera_id": agent.camera_id, "online": online})
            return {"items": items}
    def list_fall_events(self, mobile_id: str, agent_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        with self.uows() as uow:
            rows = uow.events.household_fall_events(self._household(uow, mobile_id), agent_id)
            return {"items": [{
                "id": row.id, "agent_id": row.agent_id, "frame_id": row.frame_id,
                "frame_media_id": row.frame_media_id, "captured_at": utc_iso(row.captured_at),
                "status": row.status, "analysis": row.analysis,
                "clip_media_id": row.clip_media_id, "created_at": utc_iso(row.created_at),
            } for row in rows]}
    def read_media(self, mobile_id: str, media_id: str) -> tuple[bytes, str]:
        with self.uows() as uow:
            asset = uow.frames.media(media_id)
            if asset is None or uow.agents.agent(asset.agent_id) is None or uow.agents.agent(asset.agent_id).household_id != self._household(uow, mobile_id): raise ServiceError(404, "media_not_found", "Media was not found")
            try: return self.storage.read(asset.storage_key), asset.content_type
            except FileNotFoundError as error: raise ServiceError(404, "media_not_found", "Media file is unavailable") from error
    def current_frame(self, mobile_id: str, agent_id: str, camera_id: str, *, latest: bool = False) -> dict[str, Any]:
        with self.uows() as uow:
            agent = uow.agents.agent(agent_id)
            if agent is None or agent.household_id != self._household(uow, mobile_id) or agent.camera_id != camera_id: raise ServiceError(404, "agent_not_found", "Agent or camera was not found")
            frame = uow.frames.latest_frame(agent_id, camera_id)
            now = utc_now()
            timeout = timedelta(seconds=self.http.agent_offline_after_seconds)
            if frame is None or now - as_utc(frame.received_at) > timeout:
                raise ServiceError(404, "camera_unavailable", "No recent frame from this camera")

            zones = uow.zones.camera_zones(agent_id, camera_id)
            view = uow.monitoring.camera_state(agent_id).get("zone_view", {}) if zones else {}
            aligned_id = view.get("frame_id")
            if not latest and aligned_id and aligned_id != frame.id:
                aligned = uow.frames.frame(aligned_id)
                if aligned is not None and aligned.agent_id == agent_id and aligned.camera_id == camera_id and now - as_utc(aligned.received_at) <= timeout:
                    frame = aligned

            result = {
                "frame_id": frame.id, "media_id": frame.media_id, "captured_at": utc_iso(frame.captured_at),
                "width": frame.width, "height": frame.height,
            }
            if not zones:
                return result

            projections = {}
            statuses = {}
            for zone in zones:
                record = zone_view_record(view, zone)
                status = record.get("status", READY)
                statuses[zone.id] = {"version": zone.version, "status": status}
                if status != READY:
                    continue
                if zone.reference_frame_id == frame.id:
                    projections[zone.id] = {"version": zone.version, "polygon": zone.polygon}
                elif aligned_id == frame.id and record.get("polygon") is not None:
                    projections[zone.id] = {"version": zone.version, "polygon": record["polygon"]}
            return {**result, "zone_projections": projections, "zone_view_statuses": statuses}
