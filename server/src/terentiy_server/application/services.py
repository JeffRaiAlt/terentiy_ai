"""Application-service: identity, agent protocol, mobile read model и ML queue.

Сервисы владеют транзакциями и доменными переходами, но не HTTP/FastAPI и не
деталями ML library. Так один и тот же код вызывается API-процессом и worker,
а scheduler можно заменить за интерфейсом ``MlJobQueue``.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import UUID, uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from terentiy_server.config.settings import ClipCommandConfig, HttpConfig, SecurityConfig, WorkerConfig, ZoneStorageConfig
from terentiy_server.domain.types import (
    AgentCommandStatus, AgentCommandType, FallEventStatus, MediaKind, MlJobStatus,
    PrincipalType, ZoneTriggerType, can_transition_command, command_status, COMMAND_TERMINAL_STATUSES,
)
from terentiy_server.application.installations import InstallationCodeRegistry
from terentiy_server.ml.zones import ZoneDefinition, parse_schedule
from terentiy_server.persistence.models import AccessToken, Agent, AgentCommand, AgentMlLease, AgentStatus, CapturedFrame, FallEvent, Household, MediaAsset, MlJob, MobileDevice, Zone, ZoneEvent, ZoneRule, ZoneSettings
from terentiy_server.persistence.storage import FileSystemMediaStorage
from terentiy_server.security.hashing import password_hash, password_matches, token_hash


LOGGER = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    """Стабильная application-ошибка, которую API превращает в HTTP JSON."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def utc_iso(value: datetime) -> str:
    return as_utc(value).isoformat().replace("+00:00", "Z")


def parse_timestamp(value: object, field: str) -> datetime:
    """Разобрать обязательный timezone-aware ISO-8601 timestamp в UTC."""
    if not isinstance(value, str):
        raise ServiceError(422, "invalid_request", f"{field} must be an ISO-8601 timestamp")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ServiceError(422, "invalid_request", f"{field} must be an ISO-8601 timestamp") from error
    if result.tzinfo is None:
        raise ServiceError(422, "invalid_request", f"{field} must include a timezone")
    return result.astimezone(timezone.utc)


def parse_uuid(value: object, field: str) -> str:
    """Проверить UUID и вернуть его каноническую строковую форму."""
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError, AttributeError) as error:
        raise ServiceError(422, "invalid_request", f"{field} must be a UUID") from error


def _agent(session: Session, agent_id: str) -> Agent:
    agent = session.get(Agent, agent_id)
    if agent is None:
        raise ServiceError(404, "agent_not_found", "Agent was not found")
    return agent


def _mobile_household(session: Session, mobile_id: str) -> str:
    mobile = session.get(MobileDevice, mobile_id)
    if mobile is None:
        raise ServiceError(401, "unauthorized", "Mobile device is not registered")
    return mobile.household_id


@dataclass(frozen=True)
class MlWorkItem:
    """Снимок claimed job, достаточный worker для чтения JPEG и ML-анализа.

    Он не содержит ORM entity: session закрывается после claim, а worker не
    удерживает DB-транзакцию на время тяжёлого inference.
    """
    job_id: str
    frame_id: str
    agent_id: str
    camera_id: str
    captured_at: datetime
    media_id: str
    storage_key: str
    attempt: int
    source_video_name: str | None = None
    source_video_started_at_seconds: float | None = None
    source_video_ended_at_seconds: float | None = None
    source_video_offset_seconds: float | None = None
    # Условия зон агента на момент claim. Analyzer не читает БД сам.
    zones: tuple[ZoneDefinition, ...] = ()


def zone_definition(zone: Zone, rule: ZoneRule, timezone_name: str) -> ZoneDefinition:
    """Соединить место и одно его условие в снимок для worker.

    Часы расписания считаются по часам дома (``timezone_name``). Бросает
    ``ValueError``/``TypeError`` на повреждённых данных: вызывающий решает,
    пропустить ли такое условие.
    """
    return ZoneDefinition(
        zone_id=zone.id,
        version=zone.version,
        name=zone.name,
        polygon=tuple((float(x), float(y)) for x, y in zone.polygon_json),
        trigger_type=ZoneTriggerType(rule.trigger_type),
        trigger_seconds=rule.trigger_seconds,
        schedule=parse_schedule(rule.schedule_json, timezone_name),
        rule_id=rule.id,
        rule_version=rule.version,
        state=dict(rule.state_json) if isinstance(rule.state_json, dict) else None,
    )


def _without_rule_state(analysis: dict[str, Any]) -> dict[str, Any]:
    """Копия анализа для ``captured_frames.analysis_json`` без снимков состояния условий.

    Снимок нужен только для записи в ``zone_rules.state_json``; хранить его в
    каждом кадре — лишний объём.
    """
    zones = analysis.get("zones")
    if not isinstance(zones, list):
        return analysis
    return {**analysis, "zones": [
        {key: value for key, value in item.items() if key != "rule_state"} if isinstance(item, dict) else item
        for item in zones
    ]}


def _active_zones(session: Session, agent_id: str, default_timezone: str) -> tuple[ZoneDefinition, ...]:
    """Все условия неудалённых зон агента, по одному снимку на условие.

    Повреждённое условие (например, записанное в таблицу в обход API)
    пропускается с предупреждением: зоны — дополнительная функция и не должны
    останавливать обработку кадров и распознавание падений.
    """
    settings = session.get(ZoneSettings, agent_id)
    timezone_name = settings.timezone if settings is not None and settings.timezone else default_timezone
    rows = session.execute(
        select(Zone, ZoneRule)
        .join(ZoneRule, ZoneRule.zone_id == Zone.id)
        .where(
            Zone.agent_id == agent_id,
            Zone.deleted_at.is_(None),
            ZoneRule.deleted_at.is_(None),
        )
        .order_by(Zone.created_at, ZoneRule.created_at)
    ).all()
    definitions = []
    for zone, rule in rows:
        try:
            definitions.append(zone_definition(zone, rule, timezone_name))
        except (TypeError, ValueError) as error:
            LOGGER.warning("Zone rule skipped: invalid data | agent_id=%s | zone_id=%s | rule_id=%s | error=%s", agent_id, zone.id, rule.id, error)
    return tuple(definitions)


class IdentityService:
    """Владеет активацией installation, credentials и authentication principal."""

    def __init__(self, sessions: sessionmaker[Session], installations: InstallationCodeRegistry, security: SecurityConfig) -> None:
        self.sessions, self.installations, self.security = sessions, installations, security

    def activate_mobile(self, body: dict[str, Any]) -> dict[str, str]:
        """Атомарно создать household при первом коде, device и новый bearer token."""
        device_id, pin = str(body.get("device_id", "")).strip(), str(body.get("pin", ""))
        if not device_id or not (pin.isdigit() and len(pin) == 6):
            raise ServiceError(422, "invalid_activation", "device_id and a six-digit PIN are required")
        with self.sessions.begin() as session:
            household = self._ensure_installation(session, str(body.get("installation_code", "")))
            if session.get(MobileDevice, device_id) is not None:
                raise ServiceError(409, "device_already_activated", "Mobile device is already activated")
            session.add(MobileDevice(id=device_id, household_id=household.id, pin_hash=password_hash(pin), created_at=utc_now()))
            return {"access_token": self._issue_token(session, PrincipalType.MOBILE, device_id), "token_type": "bearer", "household_id": household.id}

    def login_mobile(self, body: dict[str, Any]) -> dict[str, str]:
        with self.sessions.begin() as session:
            device = session.get(MobileDevice, str(body.get("device_id", "")))
            if device is None or not password_matches(str(body.get("pin", "")), device.pin_hash):
                raise ServiceError(401, "invalid_pin", "Device ID or PIN is invalid")
            return {"access_token": self._issue_token(session, PrincipalType.MOBILE, device.id), "token_type": "bearer", "household_id": device.household_id}

    def activate_agent(self, body: dict[str, Any]) -> dict[str, str]:
        """Зарегистрировать agent в household installation и выдать его токен."""
        required = ("agent_name", "camera_id", "software_version")
        if any(not isinstance(body.get(key), str) or not body[key].strip() for key in required):
            raise ServiceError(422, "invalid_agent_activation", f"Required fields: {', '.join(required)}")
        with self.sessions.begin() as session:
            household = self._ensure_installation(session, str(body.get("installation_code", "")))
            agent_id = str(uuid4())
            session.add(Agent(id=agent_id, household_id=household.id, name=body["agent_name"].strip(), camera_id=body["camera_id"].strip(), software_version=body["software_version"].strip(), created_at=utc_now()))
            return {"agent_id": agent_id, "device_token": self._issue_token(session, PrincipalType.AGENT, agent_id)}

    def authenticate(self, token: str, principal_type: PrincipalType) -> str:
        """Сравнить HMAC токена и его тип, затем вернуть ID владельца."""
        with self.sessions() as session:
            row = session.get(AccessToken, token_hash(token, self.security.token_pepper))
            if row is None or row.principal_type != principal_type:
                raise ServiceError(401, "unauthorized", "Valid bearer token required")
            return row.principal_id

    def _ensure_installation(self, session: Session, code: str) -> Household:
        """Проверить внешний код и лениво материализовать household в PostgreSQL."""
        installation = self.installations.find(code)
        if installation is None:
            raise ServiceError(401, "invalid_installation_code", "Installation code is invalid")
        household = session.get(Household, installation.household_id)
        if household is None:
            household = Household(id=installation.household_id, name=installation.household_name, created_at=utc_now())
            session.add(household)
            session.flush([household])
        return household

    def _issue_token(self, session: Session, principal_type: PrincipalType, principal_id: str) -> str:
        """Сгенерировать bearer token, сохранив только его HMAC в текущей транзакции."""
        token = secrets.token_urlsafe(32)
        session.add(AccessToken(token_hash=token_hash(token, self.security.token_pepper), principal_type=principal_type, principal_id=principal_id, created_at=utc_now()))
        return token


class AgentService:
    """Владеет протоколом agent: heartbeat, JPEG, команды и MP4.

Цепочка кадра: API проверяет multipart -> ``ingest_frame`` сохраняет JPEG -> в
той же DB-транзакции создаёт ``MediaAsset``, ``CapturedFrame`` и queued ``MlJob``.
При ошибке транзакции уже записанный файл удаляется компенсирующей операцией.
"""

    def __init__(self, sessions: sessionmaker[Session], storage: FileSystemMediaStorage, http: HttpConfig) -> None:
        self.sessions, self.storage, self.http = sessions, storage, http

    def update_status(self, agent_id: str, body: dict[str, Any]) -> dict[str, str]:
        """Создать или заменить последний heartbeat агента (не журнал истории)."""
        required = ("reported_at", "agent_online", "camera_connected", "stream_active", "queue_size", "software_version")
        if any(key not in body for key in required):
            raise ServiceError(422, "invalid_status", f"Required fields: {', '.join(required)}")
        reported_at = parse_timestamp(body["reported_at"], "reported_at")
        last_frame_at = parse_timestamp(body["last_frame_at"], "last_frame_at") if body.get("last_frame_at") else None
        try:
            queue_size = int(body["queue_size"])
        except (TypeError, ValueError) as error:
            raise ServiceError(422, "invalid_status", "queue_size must be an integer") from error
        if queue_size < 0:
            raise ServiceError(422, "invalid_status", "queue_size must not be negative")
        with self.sessions.begin() as session:
            _agent(session, agent_id)
            status = session.get(AgentStatus, agent_id)
            values = dict(reported_at=reported_at, agent_online=bool(body["agent_online"]), camera_connected=bool(body["camera_connected"]), stream_active=bool(body["stream_active"]), queue_size=queue_size, software_version=str(body["software_version"]), last_frame_at=last_frame_at)
            if status is None:
                session.add(AgentStatus(agent_id=agent_id, **values))
            else:
                for name, value in values.items(): setattr(status, name, value)
        return {"agent_id": agent_id, "status": "accepted"}

    def ingest_frame(self, agent_id: str, metadata: dict[str, Any], content: bytes) -> dict[str, Any]:
        """Атомарно принять JPEG и поставить единственную ML job для frame_id.

        Повтор того же frame_id того же агента возвращает существующую job. Это
        защищает от сетевого retry клиента; frame_id другого агента — конфликт.
        """
        frame_id, camera_id = parse_uuid(metadata.get("frame_id"), "frame_id"), str(metadata.get("camera_id", "")).strip()
        captured_at = parse_timestamp(metadata.get("captured_at"), "captured_at")
        try: width, height = int(metadata.get("width")), int(metadata.get("height"))
        except (TypeError, ValueError) as error: raise ServiceError(422, "invalid_frame", "width and height must be integers") from error
        if not camera_id or width <= 0 or height <= 0: raise ServiceError(422, "invalid_frame", "camera_id, width and height must be valid")
        source_video_name = metadata.get("source_video_name")
        source_fields = ("source_video_started_at_seconds", "source_video_ended_at_seconds", "source_video_offset_seconds")
        if source_video_name is not None:
            source_video_name = str(source_video_name).strip()
            if not source_video_name or len(source_video_name) > 255: raise ServiceError(422, "invalid_frame", "source_video_name must be a non-empty filename")
        elif any(name in metadata for name in source_fields):
            raise ServiceError(422, "invalid_frame", "source video boundaries require source_video_name")
        source_metadata: dict[str, Any] = {}
        if source_video_name is not None:
            source_metadata["source_video_name"] = source_video_name
            try:
                for name in source_fields:
                    value = metadata.get(name)
                    if value is not None:
                        numeric = float(value)
                        if not math.isfinite(numeric) or numeric < 0: raise ValueError
                        source_metadata[name] = numeric
            except (TypeError, ValueError) as error:
                raise ServiceError(422, "invalid_frame", "source video boundaries must be non-negative finite seconds") from error
            start, end, offset = (source_metadata.get(name) for name in source_fields)
            if start is not None and end is not None and end < start: raise ServiceError(422, "invalid_frame", "source video end must not precede start")
            if start is not None and end is not None and offset is not None and not start <= offset + start <= end: raise ServiceError(422, "invalid_frame", "source video offset is outside fragment boundaries")
        if not content.startswith(b"\xff\xd8"): raise ServiceError(422, "invalid_frame", "image must be a JPEG")
        if len(content) > self.http.max_frame_size_mb * 1024 * 1024: raise ServiceError(413, "frame_too_large", "Frame exceeds configured size limit")
        stored_key: str | None = None
        try:
            with self.sessions.begin() as session:
                existing = session.get(CapturedFrame, frame_id)
                if existing is not None:
                    if existing.agent_id != agent_id: raise ServiceError(409, "frame_id_conflict", "frame_id belongs to another agent")
                    job = session.scalar(select(MlJob).where(MlJob.frame_id == frame_id))
                    LOGGER.info("Frame ingestion is idempotent | agent_id=%s | frame_id=%s | job_id=%s", agent_id, frame_id, job.id if job else None)
                    return {"frame_id": frame_id, "job_id": job.id if job else "", "status": "accepted", "idempotent": True}
                if _agent(session, agent_id).camera_id != camera_id: raise ServiceError(422, "invalid_frame", "camera_id does not belong to this agent")
                media_id, job_id = str(uuid4()), str(uuid4())
                stored = self.storage.put(media_id, MediaKind.FRAME, ".jpg", content); stored_key = stored.storage_key
                session.add(MediaAsset(id=media_id, agent_id=agent_id, event_id=None, command_id=None, kind=MediaKind.FRAME, storage_key=stored.storage_key, content_type="image/jpeg", byte_size=stored.byte_size, sha256=stored.sha256, captured_at=captured_at, metadata_json={"frame_id": frame_id, "camera_id": camera_id, "width": width, "height": height, **source_metadata}, created_at=utc_now()))
                session.flush()
                session.add(CapturedFrame(id=frame_id, agent_id=agent_id, media_id=media_id, camera_id=camera_id, captured_at=captured_at, width=width, height=height))
                session.flush()
                session.add(MlJob(id=job_id, frame_id=frame_id, status=MlJobStatus.QUEUED, attempts=0, locked_at=None, error_message=None, created_at=utc_now(), completed_at=None))
                LOGGER.info("Frame queued for ML | agent_id=%s | frame_id=%s | job_id=%s | captured_at=%s", agent_id, frame_id, job_id, utc_iso(captured_at))
                return {"frame_id": frame_id, "job_id": job_id, "status": "accepted", "idempotent": False}
        except Exception:
            if stored_key: self.storage.delete(stored_key)
            raise

    def poll_commands(self, agent_id: str, limit: int) -> dict[str, list[dict[str, Any]]]:
        """Выдать pending/delivered команды и пометить новые как delivered.

        ``FOR UPDATE`` делает изменение статуса и выдачу одним критическим
        участком: два параллельных polling-запроса не доставят pending-команду
        дважды как новую.
        """
        with self.sessions.begin() as session:
            commands = list(session.scalars(select(AgentCommand).where(AgentCommand.agent_id == agent_id, AgentCommand.status.in_((AgentCommandStatus.PENDING, AgentCommandStatus.DELIVERED))).order_by(AgentCommand.created_at).limit(max(1, min(int(limit), 100))).with_for_update()))
            now = utc_now()
            for command in commands:
                if command_status(command.status) is AgentCommandStatus.PENDING:
                    if not can_transition_command(command.status, AgentCommandStatus.DELIVERED):
                        raise RuntimeError(f"Invalid persisted command transition: {command.id}")
                    command.status, command.delivered_at = AgentCommandStatus.DELIVERED, now
            if commands:
                LOGGER.info("Commands delivered | agent_id=%s | count=%s | command_ids=%s", agent_id, len(commands), [item.id for item in commands])
            return {"items": [{"id": item.id, "type": item.type, "payload": item.payload_json} for item in commands]}

    def acknowledge_command(self, agent_id: str, command_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Зафиксировать terminal ACK по централизованной таблице переходов."""
        try: status = command_status(str(body.get("status", "")))
        except ValueError as error: raise ServiceError(422, "invalid_command_ack", "status must be completed or failed") from error
        if status not in COMMAND_TERMINAL_STATUSES: raise ServiceError(422, "invalid_command_ack", "status must be completed or failed")
        with self.sessions.begin() as session:
            command = session.get(AgentCommand, command_id)
            if command is None or command.agent_id != agent_id: raise ServiceError(404, "command_not_found", "Command was not found for this agent")
            current_status = command_status(command.status)
            if current_status in COMMAND_TERMINAL_STATUSES:
                if current_status is not status:
                    raise ServiceError(409, "invalid_command_transition", "Command already has another terminal status")
                return {"id": command.id, "status": command.status, "idempotent": True}
            if not can_transition_command(command.status, status): raise ServiceError(409, "invalid_command_transition", "Command cannot be acknowledged from its current status")
            command.status, command.result_json = status, body.get("result") if isinstance(body.get("result"), dict) else None
            command.error_code, command.error_message, command.acknowledged_at = (str(body["error_code"]) if body.get("error_code") else None), (str(body["error_message"]) if body.get("error_message") else None), utc_now()
            LOGGER.info("Command acknowledged | agent_id=%s | command_id=%s | status=%s", agent_id, command.id, status)
            return {"id": command.id, "status": command.status, "idempotent": False}

    def ingest_clip(self, agent_id: str, metadata: dict[str, Any], content: bytes) -> dict[str, Any]:
        """Принять MP4 только для ``upload_clip`` и связать его с FallEvent.

        Unique media constraint делает повторную отправку клипа идемпотентной;
        после файла создаётся ``MediaAsset``, а ``clip_media_id`` события получает
        ссылку на него в той же транзакции.
        """
        command_id, event_id = parse_uuid(metadata.get("command_id"), "command_id"), parse_uuid(metadata.get("event_id"), "event_id")
        captured_at = parse_timestamp(metadata.get("captured_at"), "captured_at"); parse_timestamp(metadata.get("started_at"), "started_at"); parse_timestamp(metadata.get("ended_at"), "ended_at")
        if len(content) > self.http.max_clip_size_mb * 1024 * 1024: raise ServiceError(413, "clip_too_large", "Clip exceeds configured size limit")
        if len(content) < 12 or b"ftyp" not in content[:64]: raise ServiceError(422, "invalid_clip", "clip must be an MP4 file")
        stored_key: str | None = None
        try:
            with self.sessions.begin() as session:
                command = session.get(AgentCommand, command_id)
                if command is None or command.agent_id != agent_id or command.type != AgentCommandType.UPLOAD_CLIP: raise ServiceError(404, "command_not_found", "Clip command was not found for this agent")
                if command.event_id != event_id: raise ServiceError(422, "invalid_clip", "event_id does not match command")
                existing = session.scalar(select(MediaAsset).where(MediaAsset.command_id == command_id, MediaAsset.kind == MediaKind.CLIP))
                if existing is not None: return {"media_id": existing.id, "status": "accepted", "idempotent": True}
                media_id = str(uuid4()); stored = self.storage.put(media_id, MediaKind.CLIP, ".mp4", content); stored_key = stored.storage_key
                session.add(MediaAsset(id=media_id, agent_id=agent_id, event_id=event_id, command_id=command_id, kind=MediaKind.CLIP, storage_key=stored.storage_key, content_type="video/mp4", byte_size=stored.byte_size, sha256=stored.sha256, captured_at=captured_at, metadata_json=metadata, created_at=utc_now()))
                event = session.get(FallEvent, event_id)
                if event is not None: event.clip_media_id = media_id
                LOGGER.info("Clip accepted | agent_id=%s | command_id=%s | event_id=%s | media_id=%s", agent_id, command_id, event_id, media_id)
                return {"media_id": media_id, "status": "accepted", "idempotent": False}
        except Exception:
            if stored_key: self.storage.delete(stored_key)
            raise


class MobileReadService:
    """Read-model мобильного клиента с обязательной изоляцией household."""

    def __init__(self, sessions: sessionmaker[Session], storage: FileSystemMediaStorage, http: HttpConfig) -> None:
        self.sessions, self.storage, self.http = sessions, storage, http

    def list_agents(self, mobile_id: str) -> dict[str, list[dict[str, Any]]]:
        """Вернуть агентов household и вычислить online из времени heartbeat."""
        with self.sessions() as session:
            household_id, now = _mobile_household(session, mobile_id), utc_now()
            agents = list(session.scalars(select(Agent).where(Agent.household_id == household_id).order_by(Agent.created_at)))
            items = []
            for agent in agents:
                status = session.get(AgentStatus, agent.id); reported_at = status.reported_at if status else None
                online = bool(status and status.agent_online and reported_at and now - as_utc(reported_at) <= timedelta(seconds=self.http.agent_offline_after_seconds))
                items.append({"id": agent.id, "household_id": agent.household_id, "name": agent.name, "camera_id": agent.camera_id, "software_version": agent.software_version, "created_at": utc_iso(agent.created_at), "reported_at": utc_iso(reported_at) if reported_at else None, "agent_online": status.agent_online if status else None, "camera_connected": status.camera_connected if status else None, "stream_active": status.stream_active if status else None, "queue_size": status.queue_size if status else None, "last_frame_at": utc_iso(status.last_frame_at) if status and status.last_frame_at else None, "online": online})
            return {"items": items}

    def list_fall_events(self, mobile_id: str, agent_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Return only complete, downloadable fall events for one household.

        A detected fall stays internal while the agent records/uploads evidence.
        The mobile UI therefore never receives a card whose clip download button
        cannot work: visible events always carry both frame and clip media IDs.
        """
        with self.sessions() as session:
            statement = (
                select(FallEvent, Agent, CapturedFrame)
                .join(Agent, Agent.id == FallEvent.agent_id)
                .join(CapturedFrame, CapturedFrame.id == FallEvent.frame_id)
                .where(
                    Agent.household_id == _mobile_household(session, mobile_id),
                    FallEvent.clip_media_id.is_not(None),
                )
            )
            if agent_id: statement = statement.where(FallEvent.agent_id == agent_id)
            rows = session.execute(statement.order_by(FallEvent.captured_at.desc())).all()
            return {"items": [{"id": event.id, "agent_id": event.agent_id, "frame_id": event.frame_id, "frame_media_id": frame.media_id, "captured_at": utc_iso(event.captured_at), "status": event.status, "analysis": event.analysis_json, "clip_media_id": event.clip_media_id, "created_at": utc_iso(event.created_at)} for event, _agent_row, frame in rows]}

    def read_media(self, mobile_id: str, media_id: str) -> tuple[bytes, str]:
        """Авторизованно прочитать bytes media asset через join с household агента."""
        with self.sessions() as session:
            row = session.execute(select(MediaAsset, Agent).join(Agent, Agent.id == MediaAsset.agent_id).where(MediaAsset.id == media_id, Agent.household_id == _mobile_household(session, mobile_id))).first()
            if row is None: raise ServiceError(404, "media_not_found", "Media was not found")
            asset, _agent_row = row
            try: return self.storage.read(asset.storage_key), asset.content_type
            except FileNotFoundError as error: raise ServiceError(404, "media_not_found", "Media file is unavailable") from error


class MlJobQueue(Protocol):
    """Стабильный контракт worker с durable очередью.

Worker зависит от этих шести операций, поэтому PostgreSQL lease scheduler можно
заменить broker/partitioned queue без изменения analyzer и HTTP-сервисов.
"""

    def claim_next(self) -> MlWorkItem | None: ...
    def complete(self, item: MlWorkItem, analysis: dict[str, Any], *, fall_detected: bool) -> dict[str, str | None]: ...
    def fail(self, item: MlWorkItem, error: str) -> None: ...
    def abandon(self, item: MlWorkItem) -> None: ...
    def read_media(self, item: MlWorkItem) -> bytes: ...
    def release(self) -> None: ...


class PostgresMlJobQueue:
    """PostgreSQL-реализация: упорядоченные agent streams с истекающими lease.

``MlJob.locked_at`` защищает одну задачу, а ``AgentMlLease`` закрепляет за
worker весь поток конкретного агента. Вторая сущность сохраняет корректность
in-memory pose history между соседними кадрами.
"""

    def __init__(self, sessions: sessionmaker[Session], storage: FileSystemMediaStorage, worker: WorkerConfig, clips: ClipCommandConfig, worker_id: str, zones: ZoneStorageConfig = ZoneStorageConfig()) -> None:
        self.sessions, self.storage, self.worker, self.clips, self.worker_id = sessions, storage, worker, clips, worker_id
        self.zones = zones
        # Устаревшие события зон удаляются не чаще раза в час, попутно с complete().
        self._next_zone_purge_at: datetime | None = None

    def claim_next(self) -> MlWorkItem | None:
        """Вернуть следующую eligible job и атомарно перевести её в running.

        Сначала stale running jobs возвращаются в queued. Затем ``SKIP LOCKED``
        даёт параллельным worker разные jobs без ожидания. Перед lease блокируется
        Agent: два worker, выбравшие разные frames одного агента, сериализуются.
        """
        now = utc_now()
        cutoff = now - timedelta(seconds=self.worker.stale_job_after_seconds)
        with self.sessions.begin() as session:
            session.execute(update(MlJob).where(MlJob.status == MlJobStatus.RUNNING, MlJob.locked_at < cutoff).values(status=MlJobStatus.QUEUED, locked_at=None))
            candidates = list(session.scalars(
                select(MlJob)
                .join(CapturedFrame, CapturedFrame.id == MlJob.frame_id)
                .where(MlJob.status == MlJobStatus.QUEUED)
                .order_by(CapturedFrame.captured_at, MlJob.created_at)
                .with_for_update(skip_locked=True)
                .limit(32)
            ))
            for job in candidates:
                frame = session.get(CapturedFrame, job.frame_id)
                media = session.get(MediaAsset, frame.media_id) if frame else None
                if frame is None or media is None:
                    job.status, job.error_message, job.completed_at = MlJobStatus.FAILED, "Frame media is missing", now
                    continue
                # Сначала блокируем Agent, затем его lease. Так два worker,
                # выбравшие разные queued frames одного агента, сериализуются и
                # не смогут одновременно забрать поток pose history.
                session.execute(select(Agent.id).where(Agent.id == frame.agent_id).with_for_update()).scalar_one()
                lease = session.get(AgentMlLease, frame.agent_id, with_for_update=True)
                if lease is not None and as_utc(lease.expires_at) > now and lease.worker_id != self.worker_id:
                    continue
                expires_at = now + timedelta(seconds=self.worker.stale_job_after_seconds)
                # TODO(ml-state-recovery): при захвате истёкшего или чужого lease
                # восстановить из durable storage недавние pose observations,
                # timestamp cooldown и предыдущий JPEG агента. Снимок следует
                # добавить в MlJobQueue/MlWorkItem, после чего worker передаст его
                # ServerFrameAnalyzer. Не связывать analyzer напрямую с запросами
                # PostgreSQL или файловой системы.
                if lease is None:
                    session.add(AgentMlLease(agent_id=frame.agent_id, worker_id=self.worker_id, expires_at=expires_at, updated_at=now))
                else:
                    lease.worker_id, lease.expires_at, lease.updated_at = self.worker_id, expires_at, now
                job.status, job.attempts, job.locked_at = MlJobStatus.RUNNING, job.attempts + 1, now
                source = media.metadata_json
                return MlWorkItem(job.id, frame.id, frame.agent_id, frame.camera_id, frame.captured_at, media.id, media.storage_key, job.attempts, source.get("source_video_name"), source.get("source_video_started_at_seconds"), source.get("source_video_ended_at_seconds"), source.get("source_video_offset_seconds"), _active_zones(session, frame.agent_id, self.zones.default_timezone))
            return None

    def complete(self, item: MlWorkItem, analysis: dict[str, Any], *, fall_detected: bool) -> dict[str, str | None]:
        """Зафиксировать analysis и при падении создать event + clip command.

        Active lease повторно проверяется перед commit: worker с истёкшим/чужим
        lease не может записать устаревший результат. Existing FallEvent делает
        повторную обработку job идемпотентной.
        """
        with self.sessions.begin() as session:
            job = session.get(MlJob, item.job_id)
            if job is None: raise RuntimeError(f"Unknown ML job: {item.job_id}")
            frame = session.get(CapturedFrame, job.frame_id)
            if frame is None: raise RuntimeError(f"ML job has no frame: {item.job_id}")
            self._require_active_lease(session, frame.agent_id, job, item)
            frame.analysis_json = _without_rule_state(analysis); job.status, job.completed_at, job.error_message = MlJobStatus.COMPLETED, utc_now(), None
            self._record_zone_events(session, frame, analysis)
            self._purge_old_zone_events(session)
            if not fall_detected: return {"event_id": None, "command_id": None}
            event = session.scalar(select(FallEvent).where(FallEvent.frame_id == frame.id))
            if event is not None:
                command = session.scalar(select(AgentCommand).where(AgentCommand.event_id == event.id))
                return {"event_id": event.id, "command_id": command.id if command else None}
            event_id, command_id = str(uuid4()), str(uuid4())
            event = FallEvent(id=event_id, agent_id=frame.agent_id, frame_id=frame.id, captured_at=frame.captured_at, status=FallEventStatus.CONFIRMED, analysis_json=frame.analysis_json, clip_media_id=None, created_at=utc_now())
            session.add(event); session.flush([event])
            payload = {"event_id": event_id, "captured_at": utc_iso(frame.captured_at), "before_seconds": self.clips.before_seconds, "after_seconds": self.clips.after_seconds}
            frame_media = session.get(MediaAsset, frame.media_id)
            source = frame_media.metadata_json if frame_media is not None else {}
            if source.get("source_video_name"):
                # A virtual-camera event is evidence from one finite demo file.
                # Send that original MP4, not an impossible 30-second buffer cut.
                payload.update({key: source.get(key) for key in ("source_video_name", "source_video_started_at_seconds", "source_video_ended_at_seconds", "source_video_offset_seconds")})
            session.add(AgentCommand(id=command_id, agent_id=frame.agent_id, event_id=event_id, type=AgentCommandType.UPLOAD_CLIP, payload_json=payload, status=AgentCommandStatus.PENDING, result_json=None, error_code=None, error_message=None, created_at=utc_now(), delivered_at=None, acknowledged_at=None))
            return {"event_id": event_id, "command_id": command_id}

    @staticmethod
    def _record_zone_events(session: Session, frame: CapturedFrame, analysis: dict[str, Any]) -> list[str]:
        """Сохранить результат зон кадра: события, снимки состояния условий и визиты.

        Условия и зоны кадра загружаются двумя запросами, а не по одному на
        условие. Снимок состояния пишется условным ``UPDATE … WHERE version``:
        если условие изменили после claim, снимок старой версии не попадёт в
        новую. Unique ``(frame_id, rule_id)`` и предварительная проверка делают
        повторную обработку кадра идемпотентной. Условие или зона, удалённые
        между claim и complete, событий не получают.
        """
        results = [result for result in analysis.get("zones") or [] if isinstance(result, dict) and result.get("rule_id")]
        if not results:
            return []
        rules = {rule.id: rule for rule in session.scalars(select(ZoneRule).where(ZoneRule.id.in_({str(result["rule_id"]) for result in results})))}
        zones = {zone.id: zone for zone in session.scalars(select(Zone).where(Zone.id.in_({rule.zone_id for rule in rules.values()})))} if rules else {}
        existing = set(session.scalars(select(ZoneEvent.rule_id).where(ZoneEvent.frame_id == frame.id)))
        created: list[str] = []
        for result in results:
            rule = rules.get(str(result["rule_id"]))
            zone = zones.get(rule.zone_id) if rule is not None else None
            if rule is None or rule.deleted_at is not None or zone is None or zone.deleted_at is not None or zone.agent_id != frame.agent_id:
                continue
            visit_at = parse_timestamp(result["visit_at"], "visit_at") if result.get("visit_at") else None
            if visit_at is not None and (zone.last_visit_at is None or as_utc(zone.last_visit_at) < visit_at):
                zone.last_visit_at = visit_at
            if isinstance(result.get("rule_state"), dict) and result.get("rule_version") is not None:
                session.execute(
                    update(ZoneRule)
                    .where(ZoneRule.id == rule.id, ZoneRule.version == result["rule_version"], ZoneRule.deleted_at.is_(None))
                    .values(state_json=result["rule_state"])
                    .execution_options(synchronize_session=False)
                )
            event = result.get("event")
            if not isinstance(event, dict) or rule.id in existing:
                continue
            event_id = str(uuid4())
            session.add(ZoneEvent(
                id=event_id,
                agent_id=frame.agent_id,
                zone_id=zone.id,
                rule_id=rule.id,
                frame_id=frame.id,
                event_type=str(event["event_type"]),
                captured_at=frame.captured_at,
                occupied_since=parse_timestamp(event["occupied_since"], "occupied_since") if event.get("occupied_since") else None,
                left_at=parse_timestamp(event["left_at"], "left_at") if event.get("left_at") else None,
                period_start=parse_timestamp(event["period_start"], "period_start") if event.get("period_start") else None,
                period_end=parse_timestamp(event["period_end"], "period_end") if event.get("period_end") else None,
                zone_snapshot_json=event.get("zone") or {},
                analysis_json={"zone": {key: value for key, value in result.items() if key not in ("event", "rule_state")}, "track_ids": event.get("track_ids", []), "uncovered_seconds": event.get("uncovered_seconds")},
                created_at=utc_now(),
            ))
            existing.add(rule.id)
            created.append(event_id)
            LOGGER.info("Zone event created | agent_id=%s | zone_id=%s | rule_id=%s | event_id=%s | type=%s | frame_id=%s", frame.agent_id, zone.id, rule.id, event_id, event["event_type"], frame.id)
        return created

    def _purge_old_zone_events(self, session: Session) -> None:
        """Удалить события зон старше ``zones.event_retention_days`` — не чаще раза в час."""
        now = utc_now()
        if self._next_zone_purge_at is not None and now < self._next_zone_purge_at:
            return
        self._next_zone_purge_at = now + timedelta(hours=1)
        cutoff = now - timedelta(days=self.zones.event_retention_days)
        removed = session.execute(delete(ZoneEvent).where(ZoneEvent.captured_at < cutoff)).rowcount
        if removed:
            LOGGER.info("Old zone events removed | count=%s | before=%s", removed, utc_iso(cutoff))

    def fail(self, item: MlWorkItem, error: str) -> None:
        """Вернуть failed inference в queued либо terminal failed после лимита."""
        with self.sessions.begin() as session:
            job = session.get(MlJob, item.job_id)
            if job is None: return
            frame = session.get(CapturedFrame, job.frame_id)
            if frame is None or not self._has_active_lease(session, frame.agent_id, job, item): return
            if job.attempts >= self.worker.max_attempts: job.status, job.completed_at = MlJobStatus.FAILED, utc_now()
            else: job.status = MlJobStatus.QUEUED
            job.locked_at, job.error_message = None, error[:4000]

    def abandon(self, item: MlWorkItem) -> None:
        """Немедленно вернуть прерванную running job в очередь и снять её lease."""
        with self.sessions.begin() as session:
            job = session.get(MlJob, item.job_id)
            frame = session.get(CapturedFrame, job.frame_id) if job is not None else None
            if job is None or frame is None or not self._has_active_lease(session, frame.agent_id, job, item):
                return
            job.status, job.locked_at = MlJobStatus.QUEUED, None
            job.error_message = "Worker stopped before ML processing completed"
            session.execute(
                delete(AgentMlLease).where(
                    AgentMlLease.agent_id == frame.agent_id,
                    AgentMlLease.worker_id == self.worker_id,
                )
            )

    def read_media(self, item: MlWorkItem) -> bytes:
        return self.storage.read(item.storage_key)

    def release(self) -> None:
        """Снять все lease данного worker при штатном завершении процесса."""
        with self.sessions.begin() as session:
            session.execute(delete(AgentMlLease).where(AgentMlLease.worker_id == self.worker_id))

    def _has_active_lease(self, session: Session, agent_id: str, job: MlJob, item: MlWorkItem) -> bool:
        """Проверить владельца, срок lease, running status и номер попытки job."""
        lease = session.get(AgentMlLease, agent_id)
        return bool(
            lease
            and lease.worker_id == self.worker_id
            and as_utc(lease.expires_at) >= utc_now()
            and job.status == MlJobStatus.RUNNING
            and job.attempts == item.attempt
        )

    def _require_active_lease(self, session: Session, agent_id: str, job: MlJob, item: MlWorkItem) -> None:
        if not self._has_active_lease(session, agent_id, job, item):
            raise RuntimeError(f"ML job lease was lost: {item.job_id}")


def parse_multipart_metadata(value: str) -> dict[str, Any]:
    """Разобрать JSON-часть multipart и принять только объект верхнего уровня."""
    try: result = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error: raise ServiceError(422, "invalid_metadata", "metadata must be a JSON object") from error
    if not isinstance(result, dict): raise ServiceError(422, "invalid_metadata", "metadata must be a JSON object")
    return result
