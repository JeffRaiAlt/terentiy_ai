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

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from terentiy_server.config.settings import ClipCommandConfig, HttpConfig, SecurityConfig, WorkerConfig, ZoneStorageConfig
from terentiy_server.domain.types import (
    AgentCommandStatus, AgentCommandType, EventType, FallEventStatus, MediaKind, MlJobStatus,
    PrincipalType, ZoneTemplate, ZoneTriggerType, can_transition_command, command_status, COMMAND_TERMINAL_STATUSES,
)
from terentiy_server.application.installations import InstallationCodeRegistry
from terentiy_server.ml.zones import ZoneDefinition, parse_schedule, polygon_error, validate_timezone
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

    def list_events(self, mobile_id: str, agent_id: str | None = None, event_type: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Вернуть общую ленту событий household: падения и события зон.

        Падение остаётся внутренним, пока агент не загрузит клип: карточка
        падения в UI всегда имеет рабочую кнопку видео. Для zone-события
        обязательное доказательство — кадр, ``clip_media_id`` равен ``null``.
        """
        if event_type is not None:
            try:
                event_type = EventType(event_type).value
            except ValueError as error:
                raise ServiceError(422, "invalid_request", "event_type is not supported") from error
        with self.sessions() as session:
            household_id = _mobile_household(session, mobile_id)
            items: list[tuple[datetime, dict[str, Any]]] = []
            if event_type in (None, EventType.POSSIBLE_FALL):
                statement = (
                    select(FallEvent, CapturedFrame)
                    .join(Agent, Agent.id == FallEvent.agent_id)
                    .join(CapturedFrame, CapturedFrame.id == FallEvent.frame_id)
                    .where(Agent.household_id == household_id, FallEvent.clip_media_id.is_not(None))
                )
                if agent_id: statement = statement.where(FallEvent.agent_id == agent_id)
                for event, frame in session.execute(statement).all():
                    items.append((as_utc(event.captured_at), {"id": event.id, "agent_id": event.agent_id, "event_type": EventType.POSSIBLE_FALL.value, "frame_id": event.frame_id, "frame_media_id": frame.media_id, "captured_at": utc_iso(event.captured_at), "status": event.status, "analysis": event.analysis_json, "clip_media_id": event.clip_media_id, "zone": None, "created_at": utc_iso(event.created_at)}))
            if event_type != EventType.POSSIBLE_FALL:
                # Outer join: кадр события мог быть удалён (``frame_id`` → NULL),
                # а карточке хватает снимка зоны.
                statement = (
                    select(ZoneEvent, CapturedFrame)
                    .join(Agent, Agent.id == ZoneEvent.agent_id)
                    .outerjoin(CapturedFrame, CapturedFrame.id == ZoneEvent.frame_id)
                    .where(Agent.household_id == household_id)
                )
                if agent_id: statement = statement.where(ZoneEvent.agent_id == agent_id)
                if event_type: statement = statement.where(ZoneEvent.event_type == event_type)
                for event, frame in session.execute(statement).all():
                    snapshot = dict(event.zone_snapshot_json)
                    zone = {
                        "zone_id": event.zone_id,
                        "rule_id": event.rule_id,
                        "name": snapshot.get("name"),
                        "polygon": snapshot.get("polygon"),
                        "trigger": snapshot.get("trigger"),
                        "schedule": snapshot.get("schedule"),
                        "occupied_since": utc_iso(event.occupied_since) if event.occupied_since else None,
                        "left_at": utc_iso(event.left_at) if event.left_at else None,
                        "period_start": utc_iso(event.period_start) if event.period_start else None,
                        "period_end": utc_iso(event.period_end) if event.period_end else None,
                    }
                    items.append((as_utc(event.captured_at), {"id": event.id, "agent_id": event.agent_id, "event_type": event.event_type, "frame_id": event.frame_id, "frame_media_id": frame.media_id if frame is not None else None, "captured_at": utc_iso(event.captured_at), "status": FallEventStatus.CONFIRMED.value, "analysis": event.analysis_json, "clip_media_id": None, "zone": zone, "created_at": utc_iso(event.created_at)}))
            items.sort(key=lambda pair: pair[0], reverse=True)
            return {"items": [item for _captured_at, item in items]}

    def list_fall_events(self, mobile_id: str, agent_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Совместимый вызов только для падений."""
        return self.list_events(mobile_id, agent_id, EventType.POSSIBLE_FALL.value)

    def read_media(self, mobile_id: str, media_id: str) -> tuple[bytes, str]:
        """Авторизованно прочитать bytes media asset через join с household агента."""
        with self.sessions() as session:
            row = session.execute(select(MediaAsset, Agent).join(Agent, Agent.id == MediaAsset.agent_id).where(MediaAsset.id == media_id, Agent.household_id == _mobile_household(session, mobile_id))).first()
            if row is None: raise ServiceError(404, "media_not_found", "Media was not found")
            asset, _agent_row = row
            try: return self.storage.read(asset.storage_key), asset.content_type
            except FileNotFoundError as error: raise ServiceError(404, "media_not_found", "Media file is unavailable") from error


MAX_ZONES_PER_AGENT = 10
MAX_RULES_PER_ZONE = 5
MAX_ZONE_NAME_LENGTH = 40
# «Дольше …» и «ушёл и не вернулся …»: от 10 секунд до 4 часов.
ZONE_TRIGGER_SECONDS_RANGE = (10, 14_400)
# «Не посещал N дней»: целое число суток, верхнюю границу выбирает пользователь.
ZONE_NO_VISIT_DAYS_RANGE = (1, 30)
DAY_SECONDS = 86_400


class ZoneService:
    """Критические зоны агента: места, их условия, настройки и кадр для разметки.

    Зону можно создать сразу с условиями, добавить условие к существующей или
    одним запросом сохранить место вместе с итоговым списком условий —
    последнее атомарно и используется редактором приложения.

    Mobile token видит только агентов своего household; чужой агент неотличим
    от несуществующего (``404``). Изменение зоны или условия увеличивает его
    ``version``, а ``PUT`` требует текущую версию (оптимистическая блокировка).
    Любое изменение увеличивает ``zone_settings.zones_version`` агента.
    """

    def __init__(self, sessions: sessionmaker[Session], http: HttpConfig, zones: ZoneStorageConfig = ZoneStorageConfig()) -> None:
        self.sessions, self.http, self.zones = sessions, http, zones

    def current_frame(self, mobile_id: str, agent_id: str) -> dict[str, Any]:
        """Вернуть последний принятый кадр агента, если он не устарел."""
        with self.sessions() as session:
            self._household_agent(session, mobile_id, agent_id)
            frame = session.scalar(select(CapturedFrame).where(CapturedFrame.agent_id == agent_id).order_by(CapturedFrame.captured_at.desc()).limit(1))
            max_age = timedelta(seconds=self.http.agent_offline_after_seconds)
            if frame is None or utc_now() - as_utc(frame.received_at or frame.captured_at) > max_age:
                raise ServiceError(404, "camera_unavailable", "No recent frame from this camera")
            return {"frame_id": frame.id, "media_id": frame.media_id, "captured_at": utc_iso(frame.captured_at), "width": frame.width, "height": frame.height}

    # --- настройки ------------------------------------------------------------

    def update_settings(self, mobile_id: str, agent_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Задать часовой пояс дома: по нему считаются часы во всех расписаниях агента."""
        try:
            timezone_name = validate_timezone(body.get("timezone") if isinstance(body, dict) else None)
        except ValueError as error:
            raise ServiceError(422, "invalid_zone_settings", str(error)) from error
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            settings = self._settings(session, agent_id)
            if settings.timezone != timezone_name:
                settings.timezone = timezone_name
                self._touch(settings)
                LOGGER.info("Zone settings updated | agent_id=%s | timezone=%s", agent_id, timezone_name)
            return self._settings_json(settings)

    # --- зоны ---------------------------------------------------------------

    def list_zones(self, mobile_id: str, agent_id: str) -> dict[str, Any]:
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            settings = self._settings(session, agent_id)
            zones = list(session.scalars(
                select(Zone).where(Zone.agent_id == agent_id, Zone.deleted_at.is_(None)).order_by(Zone.created_at)
            ))
            by_zone: dict[str, list[ZoneRule]] = {}
            if zones:
                for rule in session.scalars(
                    select(ZoneRule)
                    .where(ZoneRule.zone_id.in_([zone.id for zone in zones]), ZoneRule.deleted_at.is_(None))
                    .order_by(ZoneRule.created_at)
                ):
                    by_zone.setdefault(rule.zone_id, []).append(rule)
            return {
                **self._settings_json(settings),
                "items": [self._zone_json(zone, by_zone.get(zone.id, [])) for zone in zones],
            }

    def create_zone(self, mobile_id: str, agent_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Создать место и, если переданы, сразу его условия (``rules``)."""
        raw_rules = self._raw_rules(body.get("rules", []))
        with self.sessions.begin() as session:
            agent = self._household_agent(session, mobile_id, agent_id)
            values = self._zone_values(session, agent_id, body)
            rule_values = [self._rule_values(item) for item in raw_rules]
            count = session.scalar(select(func.count()).select_from(Zone).where(Zone.agent_id == agent_id, Zone.deleted_at.is_(None))) or 0
            if count >= MAX_ZONES_PER_AGENT:
                raise ServiceError(422, "zone_limit_reached", f"An agent can have at most {MAX_ZONES_PER_AGENT} zones")
            now = utc_now()
            zone = Zone(id=str(uuid4()), agent_id=agent_id, camera_id=agent.camera_id, version=1, created_at=now, updated_at=now, deleted_at=None, **values)
            session.add(zone)
            session.flush()
            rules = [self._new_rule(zone.id, item, now) for item in rule_values]
            session.add_all(rules)
            self._touch(self._settings(session, agent_id))
            session.flush()
            LOGGER.info("Zone created | agent_id=%s | zone_id=%s | rules=%s", agent_id, zone.id, [rule.trigger_type for rule in rules])
            return self._zone_json(zone, rules)

    def update_zone(self, mobile_id: str, agent_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Изменить место и, если передан ``rules``, заменить список условий целиком.

        Всё выполняется в одной транзакции: либо сохраняется и место, и
        условия, либо ничего. В ``rules`` условие с ``rule_id`` остаётся (и
        меняется, если отличается), без ``rule_id`` — создаётся, а условия
        зоны, которых в списке нет, удаляются. Без ``rules`` условия не трогаются.
        """
        raw_rules = self._raw_rules(body["rules"]) if body.get("rules") is not None else None
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            zone = self._zone(session, agent_id, zone_id)
            self._require_version(body, zone.version, "zone_version_conflict", "Zone was changed on another device")
            values = self._zone_values(session, agent_id, body)
            if "reference_frame_id" not in body:
                values.pop("reference_media_id")
            now = utc_now()
            for name, value in values.items():
                setattr(zone, name, value)
            zone.version, zone.updated_at = zone.version + 1, now
            if raw_rules is not None:
                self._replace_rules(session, zone, raw_rules, now)
            self._touch(self._settings(session, agent_id))
            session.flush()
            LOGGER.info("Zone updated | agent_id=%s | zone_id=%s | version=%s | rules_replaced=%s", agent_id, zone.id, zone.version, raw_rules is not None)
            return self._zone_json(zone, self._rules(session, zone.id))

    def delete_zone(self, mobile_id: str, agent_id: str, zone_id: str) -> None:
        """Удалить место вместе с его условиями. Прошлые события остаются."""
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            zone = self._zone(session, agent_id, zone_id)
            now = utc_now()
            zone.deleted_at, zone.updated_at, zone.version = now, now, zone.version + 1
            for rule in self._rules(session, zone.id):
                self._soft_delete_rule(rule, now)
            self._touch(self._settings(session, agent_id))
            LOGGER.info("Zone deleted | agent_id=%s | zone_id=%s", agent_id, zone.id)

    # --- условия ------------------------------------------------------------

    def create_rule(self, mobile_id: str, agent_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Добавить условие к существующей зоне."""
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            zone = self._zone(session, agent_id, zone_id)
            values = self._rule_values(body)
            if len(self._rules(session, zone.id)) >= MAX_RULES_PER_ZONE:
                raise ServiceError(422, "zone_rule_limit_reached", f"A zone can have at most {MAX_RULES_PER_ZONE} conditions")
            rule = self._new_rule(zone.id, values, utc_now())
            session.add(rule)
            self._touch(self._settings(session, agent_id))
            session.flush()
            LOGGER.info("Zone rule created | zone_id=%s | rule_id=%s | trigger=%s", zone.id, rule.id, rule.trigger_type)
            return self._rule_json(rule)

    def update_rule(self, mobile_id: str, agent_id: str, zone_id: str, rule_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            zone = self._zone(session, agent_id, zone_id)
            rule = self._rule(session, zone.id, rule_id)
            self._require_version(body, rule.version, "zone_rule_version_conflict", "Condition was changed on another device")
            self._apply_rule_values(rule, self._rule_values(body), utc_now())
            self._touch(self._settings(session, agent_id))
            LOGGER.info("Zone rule updated | zone_id=%s | rule_id=%s | version=%s", zone.id, rule.id, rule.version)
            return self._rule_json(rule)

    def delete_rule(self, mobile_id: str, agent_id: str, zone_id: str, rule_id: str) -> None:
        with self.sessions.begin() as session:
            self._household_agent(session, mobile_id, agent_id)
            zone = self._zone(session, agent_id, zone_id)
            rule = self._rule(session, zone.id, rule_id)
            self._soft_delete_rule(rule, utc_now())
            self._touch(self._settings(session, agent_id))
            LOGGER.info("Zone rule deleted | zone_id=%s | rule_id=%s", zone.id, rule.id)

    # --- общее --------------------------------------------------------------

    def _replace_rules(self, session: Session, zone: Zone, raw_rules: list[Any], now: datetime) -> None:
        current = {rule.id: rule for rule in self._rules(session, zone.id)}
        kept: set[str] = set()
        plan: list[tuple[ZoneRule | None, dict[str, Any]]] = []
        for item in raw_rules:
            values = self._rule_values(item)
            rule_id = item.get("rule_id")
            if rule_id is None:
                plan.append((None, values))
                continue
            rule = current.get(str(rule_id))
            if rule is None or rule.id in kept:
                raise ServiceError(422, "invalid_zone_rule", f"rule_id {rule_id} is not a condition of this zone")
            kept.add(rule.id)
            plan.append((rule, values))
        for rule_id, rule in current.items():
            if rule_id not in kept:
                self._soft_delete_rule(rule, now)
        for rule, values in plan:
            if rule is None:
                session.add(self._new_rule(zone.id, values, now))
            elif any(getattr(rule, name) != value for name, value in values.items()):
                self._apply_rule_values(rule, values, now)

    @staticmethod
    def _raw_rules(value: Any) -> list[Any]:
        if not isinstance(value, list) or len(value) > MAX_RULES_PER_ZONE:
            raise ServiceError(422, "invalid_zone_rule", f"rules must be a list of at most {MAX_RULES_PER_ZONE} conditions")
        return value

    @staticmethod
    def _new_rule(zone_id: str, values: dict[str, Any], now: datetime) -> ZoneRule:
        return ZoneRule(id=str(uuid4()), zone_id=zone_id, version=1, state_json=None, created_at=now, updated_at=now, deleted_at=None, **values)

    @staticmethod
    def _apply_rule_values(rule: ZoneRule, values: dict[str, Any], now: datetime) -> None:
        for name, value in values.items():
            setattr(rule, name, value)
        # Изменённое условие проверяется с чистого листа.
        rule.state_json = None
        rule.version, rule.updated_at = rule.version + 1, now

    @staticmethod
    def _soft_delete_rule(rule: ZoneRule, now: datetime) -> None:
        rule.deleted_at, rule.updated_at, rule.version = now, now, rule.version + 1

    @staticmethod
    def _settings(session: Session, agent_id: str) -> ZoneSettings:
        settings = session.get(ZoneSettings, agent_id, with_for_update=True)
        if settings is None:
            settings = ZoneSettings(agent_id=agent_id, timezone=None, zones_version=0, updated_at=utc_now())
            session.add(settings)
            session.flush()
        return settings

    @staticmethod
    def _touch(settings: ZoneSettings) -> None:
        settings.zones_version, settings.updated_at = settings.zones_version + 1, utc_now()

    def _settings_json(self, settings: ZoneSettings) -> dict[str, Any]:
        return {
            "zones_version": settings.zones_version,
            # Часовой пояс дома: по нему считаются часы во всех расписаниях.
            "timezone": settings.timezone or self.zones.default_timezone,
            "timezone_configured": settings.timezone is not None,
        }

    @staticmethod
    def _household_agent(session: Session, mobile_id: str, agent_id: str) -> Agent:
        agent = session.get(Agent, agent_id)
        if agent is None or agent.household_id != _mobile_household(session, mobile_id):
            raise ServiceError(404, "agent_not_found", "Agent was not found")
        return agent

    @staticmethod
    def _zone(session: Session, agent_id: str, zone_id: str) -> Zone:
        zone = session.get(Zone, zone_id)
        if zone is None or zone.agent_id != agent_id or zone.deleted_at is not None:
            raise ServiceError(404, "zone_not_found", "Zone was not found")
        return zone

    @staticmethod
    def _rule(session: Session, zone_id: str, rule_id: str) -> ZoneRule:
        rule = session.get(ZoneRule, rule_id)
        if rule is None or rule.zone_id != zone_id or rule.deleted_at is not None:
            raise ServiceError(404, "zone_rule_not_found", "Condition was not found")
        return rule

    @staticmethod
    def _rules(session: Session, zone_id: str) -> list[ZoneRule]:
        return list(session.scalars(
            select(ZoneRule).where(ZoneRule.zone_id == zone_id, ZoneRule.deleted_at.is_(None)).order_by(ZoneRule.created_at)
        ))

    @staticmethod
    def _require_version(body: dict[str, Any], current: int, code: str, message: str) -> None:
        version = body.get("version")
        if not isinstance(version, int) or isinstance(version, bool):
            raise ServiceError(422, "invalid_zone", "version must be an integer")
        if version != current:
            raise ServiceError(409, code, message)

    @staticmethod
    def _zone_values(session: Session, agent_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Проверить место из тела запроса и вернуть значения колонок ``Zone``."""
        def invalid(message: str) -> ServiceError:
            return ServiceError(422, "invalid_zone", message)

        name = body.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > MAX_ZONE_NAME_LENGTH:
            raise invalid(f"name must be 1-{MAX_ZONE_NAME_LENGTH} characters")
        try:
            template = ZoneTemplate(str(body.get("template", ZoneTemplate.CUSTOM)))
        except ValueError as error:
            raise invalid("template is not supported") from error
        raw_polygon = body.get("polygon")
        if not isinstance(raw_polygon, list) or not all(
            isinstance(point, list) and len(point) == 2 and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in point)
            for point in raw_polygon
        ):
            raise invalid("polygon must be a list of [x, y] pairs")
        polygon = [(float(x), float(y)) for x, y in raw_polygon]
        if (error := polygon_error(polygon)) is not None:
            raise invalid(error)
        reference_media_id = None
        if body.get("reference_frame_id") is not None:
            frame = session.get(CapturedFrame, parse_uuid(body["reference_frame_id"], "reference_frame_id"))
            if frame is None or frame.agent_id != agent_id:
                raise invalid("reference_frame_id is not a frame of this agent")
            reference_media_id = frame.media_id
        return {
            "name": name.strip(),
            "template": template.value,
            "polygon_json": [[round(x, 6), round(y, 6)] for x, y in polygon],
            "reference_media_id": reference_media_id,
        }

    @staticmethod
    def _rule_values(body: Any) -> dict[str, Any]:
        """Проверить условие из тела запроса и вернуть значения колонок ``ZoneRule``.

        Часовой пояс в ``schedule`` не хранится: часы считаются по часам дома
        (``zone_settings.timezone``), поэтому присланный клиентом пояс
        игнорируется.
        """
        def invalid(message: str) -> ServiceError:
            return ServiceError(422, "invalid_zone_rule", message)

        if not isinstance(body, dict):
            raise invalid("condition must be an object")
        trigger = body.get("trigger")
        if not isinstance(trigger, dict):
            raise invalid("trigger must be an object")
        try:
            trigger_type = ZoneTriggerType(str(trigger.get("type")))
        except ValueError as error:
            raise invalid("trigger.type must be instant, dwell, absence, missed_window or no_visit") from error
        seconds = trigger.get("seconds")
        is_int = isinstance(seconds, int) and not isinstance(seconds, bool)
        if trigger_type in (ZoneTriggerType.INSTANT, ZoneTriggerType.MISSED_WINDOW):
            if seconds is not None:
                raise invalid(f"trigger.seconds is not used for {trigger_type.value} conditions")
        elif trigger_type is ZoneTriggerType.NO_VISIT:
            low, high = ZONE_NO_VISIT_DAYS_RANGE
            if not is_int or seconds % DAY_SECONDS or not low <= seconds // DAY_SECONDS <= high:
                raise invalid(f"trigger.seconds must be a whole number of days from {low} to {high} (multiple of {DAY_SECONDS})")
        else:
            low, high = ZONE_TRIGGER_SECONDS_RANGE
            if not is_int or not low <= seconds <= high:
                raise invalid(f"trigger.seconds must be an integer from {low} to {high}")
        try:
            schedule = parse_schedule(body.get("schedule"), "UTC")
        except ValueError as error:
            raise invalid(str(error)) from error
        if trigger_type is ZoneTriggerType.MISSED_WINDOW and schedule is None:
            raise invalid("missed_window conditions require a schedule")
        if trigger_type is ZoneTriggerType.NO_VISIT and schedule is not None:
            raise invalid("no_visit conditions do not use a schedule")
        return {
            "trigger_type": trigger_type.value,
            "trigger_seconds": seconds,
            "schedule_json": schedule.as_stored_json() if schedule else None,
        }

    @staticmethod
    def _rule_json(rule: ZoneRule) -> dict[str, Any]:
        trigger: dict[str, Any] = {"type": rule.trigger_type}
        if rule.trigger_seconds is not None:
            trigger["seconds"] = rule.trigger_seconds
        return {
            "rule_id": rule.id,
            "trigger": trigger,
            "schedule": rule.schedule_json,
            "version": rule.version,
            "created_at": utc_iso(rule.created_at),
            "updated_at": utc_iso(rule.updated_at),
        }

    @classmethod
    def _zone_json(cls, zone: Zone, rules: list[ZoneRule]) -> dict[str, Any]:
        return {
            "zone_id": zone.id,
            "agent_id": zone.agent_id,
            "camera_id": zone.camera_id,
            "name": zone.name,
            "template": zone.template,
            "polygon": zone.polygon_json,
            "reference_media_id": zone.reference_media_id,
            "last_visit_at": utc_iso(zone.last_visit_at) if zone.last_visit_at else None,
            "version": zone.version,
            "rules": [cls._rule_json(rule) for rule in rules if rule.deleted_at is None],
            "created_at": utc_iso(zone.created_at),
            "updated_at": utc_iso(zone.updated_at),
        }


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
