"""Use-cases edge-agent протокола без SQLAlchemy-зависимости."""
from __future__ import annotations

import math
import logging
from dataclasses import replace
from typing import Any
from uuid import uuid4

from terentiy_server.application.common import ServiceError, parse_timestamp, parse_uuid, utc_now
from terentiy_server.application.repositories import AgentRecord, FrameRecord, MediaRecord, MlJobRecord
from terentiy_server.application.service_interfaces import MediaService
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory
from terentiy_server.application.monitoring_interruptions import interrupt_observations
from terentiy_server.config.settings import HttpConfig
from terentiy_server.domain.types import AgentCommandStatus, AgentCommandType, MediaKind, MlJobStatus, can_transition_command, command_status, COMMAND_TERMINAL_STATUSES


class SqlAlchemyAgentService:
    def __init__(self, uows: UnitOfWorkFactory, storage: MediaService, http: HttpConfig) -> None: self.uows, self.storage, self.http = uows, storage, http
    def _agent(self, uow: ServerUnitOfWork, agent_id: str) -> AgentRecord:
        agent = uow.agents.agent(agent_id)
        if agent is None: raise ServiceError(404, "agent_not_found", "Agent was not found")
        return agent
    def update_status(self, agent_id: str, body: dict[str, Any]) -> dict[str, str]:
        required = ("reported_at", "agent_online", "camera_connected", "stream_active", "queue_size", "software_version")
        if any(key not in body for key in required): raise ServiceError(422, "invalid_status", f"Required fields: {', '.join(required)}")
        try: queue_size = int(body["queue_size"])
        except (TypeError, ValueError) as error: raise ServiceError(422, "invalid_status", "queue_size must be an integer") from error
        if queue_size < 0: raise ServiceError(422, "invalid_status", "queue_size must not be negative")
        values = {"reported_at": parse_timestamp(body["reported_at"], "reported_at"), "agent_online": bool(body["agent_online"]), "camera_connected": bool(body["camera_connected"]), "stream_active": bool(body["stream_active"]), "queue_size": queue_size, "software_version": str(body["software_version"]), "last_frame_at": parse_timestamp(body["last_frame_at"], "last_frame_at") if body.get("last_frame_at") else None}
        with self.uows() as uow:
            self._agent(uow, agent_id)
            uow.monitoring.lock_camera(agent_id)
            uow.agents.save_status(agent_id, values)
            if not all(values[name] for name in ("agent_online", "camera_connected", "stream_active")):
                interrupt_observations(uow, agent_id, utc_now())
        return {"agent_id": agent_id, "status": "accepted"}
    def ingest_frame(self, agent_id: str, metadata: dict[str, Any], content: bytes) -> dict[str, Any]:
        frame_id, camera_id, captured_at = parse_uuid(metadata.get("frame_id"), "frame_id"), str(metadata.get("camera_id", "")).strip(), parse_timestamp(metadata.get("captured_at"), "captured_at")
        try: width, height = int(metadata.get("width")), int(metadata.get("height"))
        except (TypeError, ValueError) as error: raise ServiceError(422, "invalid_frame", "width and height must be integers") from error
        if not camera_id or width <= 0 or height <= 0 or not content.startswith(b"\xff\xd8"): raise ServiceError(422, "invalid_frame", "camera_id, dimensions and JPEG must be valid")
        if len(content) > self.http.max_frame_size_mb * 1024 * 1024: raise ServiceError(413, "frame_too_large", "Frame exceeds configured size limit")
        source = self._source_metadata(metadata); stored_key: str | None = None
        try:
            with self.uows() as uow:
                existing = uow.frames.frame(frame_id)
                if existing:
                    if existing.agent_id != agent_id: raise ServiceError(409, "frame_id_conflict", "frame_id belongs to another agent")
                    job = uow.jobs.job_for_frame(frame_id); return {"frame_id": frame_id, "job_id": job.id if job else "", "status": "accepted", "idempotent": True}
                agent = self._agent(uow, agent_id)
                if agent.camera_id != camera_id: raise ServiceError(422, "invalid_frame", "camera_id does not belong to this agent")
                media_id, job_id = str(uuid4()), str(uuid4()); stored = self.storage.put(media_id, MediaKind.FRAME, ".jpg", content); stored_key = stored.storage_key; now = utc_now()
                logging.getLogger(__name__).info("Frame media stored | frame_id=%s | media_id=%s | job_id=%s", frame_id, media_id, job_id)
                uow.frames.save_media(MediaRecord(media_id, agent_id, MediaKind.FRAME, stored.storage_key, "image/jpeg", stored.byte_size, stored.sha256, captured_at, {"frame_id": frame_id, "camera_id": camera_id, "width": width, "height": height, **source}, now))
                uow.frames.save_frame(FrameRecord(frame_id, agent_id, media_id, camera_id, captured_at, now, width, height, None)); uow.jobs.save_job(MlJobRecord(job_id, frame_id, MlJobStatus.QUEUED, 0, None, None, now, None))
                return {"frame_id": frame_id, "job_id": job_id, "status": "accepted", "idempotent": False}
        except Exception:
            if stored_key: self.storage.delete(stored_key)
            raise
    @staticmethod
    def _source_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        name = metadata.get("source_video_name"); fields = ("source_video_started_at_seconds", "source_video_ended_at_seconds", "source_video_offset_seconds")
        if name is None:
            if any(field in metadata for field in fields): raise ServiceError(422, "invalid_frame", "source video boundaries require source_video_name")
            return {}
        if not isinstance(name, str) or not name.strip() or len(name) > 255: raise ServiceError(422, "invalid_frame", "source_video_name must be a non-empty filename")
        result: dict[str, Any] = {"source_video_name": name.strip()}
        try:
            for field in fields:
                if metadata.get(field) is not None:
                    value = float(metadata[field]);
                    if not math.isfinite(value) or value < 0: raise ValueError
                    result[field] = value
        except (TypeError, ValueError) as error: raise ServiceError(422, "invalid_frame", "source video boundaries must be non-negative finite seconds") from error
        return result
    def poll_commands(self, agent_id: str, limit: int) -> dict[str, list[dict[str, Any]]]:
        with self.uows() as uow:
            items = uow.commands.pending_commands(agent_id, max(1, min(int(limit), 100))); now = utc_now()
            for item in items:
                if item.status is AgentCommandStatus.PENDING:
                    uow.commands.save_command(replace(item, status=AgentCommandStatus.DELIVERED, delivered_at=now))
            return {"items": [{"id": item.id, "type": item.type, "payload": item.payload} for item in items]}
    def acknowledge_command(self, agent_id: str, command_id: str, body: dict[str, Any]) -> dict[str, Any]:
        try: status = command_status(str(body.get("status", "")))
        except ValueError as error: raise ServiceError(422, "invalid_command_ack", "status must be completed or failed") from error
        if status not in COMMAND_TERMINAL_STATUSES: raise ServiceError(422, "invalid_command_ack", "status must be completed or failed")
        with self.uows() as uow:
            command = uow.commands.command(command_id)
            if command is None or command.agent_id != agent_id: raise ServiceError(404, "command_not_found", "Command was not found for this agent")
            current = command.status
            if current in COMMAND_TERMINAL_STATUSES:
                if current is not status: raise ServiceError(409, "invalid_command_transition", "Command already has another terminal status")
                return {"id": command_id, "status": current, "idempotent": True}
            if not can_transition_command(current, status): raise ServiceError(409, "invalid_command_transition", "Command cannot be acknowledged from its current status")
            uow.commands.save_command(replace(
                command, status=status,
                result=body.get("result") if isinstance(body.get("result"), dict) else None,
                error_code=str(body["error_code"]) if body.get("error_code") else None,
                error_message=str(body["error_message"]) if body.get("error_message") else None,
                acknowledged_at=utc_now(),
            ))
            return {"id": command_id, "status": status, "idempotent": False}
    def ingest_clip(self, agent_id: str, metadata: dict[str, Any], content: bytes) -> dict[str, Any]:
        command_id, event_id = parse_uuid(metadata.get("command_id"), "command_id"), parse_uuid(metadata.get("event_id"), "event_id"); captured_at = parse_timestamp(metadata.get("captured_at"), "captured_at")
        if len(content) > self.http.max_clip_size_mb * 1024 * 1024 or len(content) < 12 or b"ftyp" not in content[:64]: raise ServiceError(422, "invalid_clip", "clip must be a valid MP4 within configured size")
        stored_key: str | None = None
        try:
            with self.uows() as uow:
                command = uow.commands.command(command_id)
                if command is None or command.agent_id != agent_id or command.type is not AgentCommandType.UPLOAD_CLIP: raise ServiceError(404, "command_not_found", "Clip command was not found for this agent")
                if command.event_id != event_id: raise ServiceError(422, "invalid_clip", "event_id does not match command")
                existing = uow.frames.media_for_command(command_id, MediaKind.CLIP)
                if existing: return {"media_id": existing.id, "status": "accepted", "idempotent": True}
                media_id = str(uuid4()); stored = self.storage.put(media_id, MediaKind.CLIP, ".mp4", content); stored_key = stored.storage_key
                event = uow.events.event(event_id)
                if event is None: raise ServiceError(404, "event_not_found", "Fall event was not found")
                uow.frames.save_media(MediaRecord(media_id, agent_id, MediaKind.CLIP, stored.storage_key, "video/mp4", stored.byte_size, stored.sha256, captured_at, metadata, utc_now(), event_id, command_id)); uow.events.save_event(replace(event, clip_media_id=media_id))
                return {"media_id": media_id, "status": "accepted", "idempotent": False}
        except Exception:
            if stored_key: self.storage.delete(stored_key)
            raise
