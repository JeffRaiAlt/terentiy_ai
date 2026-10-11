"""SQLAlchemy-модель PostgreSQL независимого сервера.

Entity описывают только постоянное состояние и связи. Правила переходов
статусов, авторизация и queue lease находятся в service/domain_types, чтобы
ORM-модель не превращалась в второй слой бизнес-логики.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Общий declarative base, по которому Alembic получает metadata таблиц."""
    pass


class Household(Base):
    """Домохозяйство — граница изоляции данных мобильного клиента и агентов."""
    __tablename__ = "households"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class MobileDevice(Base):
    """Активированное мобильное устройство с hash PIN, а не исходным PIN."""
    __tablename__ = "mobile_devices"

    id: Mapped[str] = mapped_column(String(255), primary_key=True)
    household_id: Mapped[str] = mapped_column(ForeignKey("households.id", ondelete="CASCADE"), nullable=False, index=True)
    pin_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class Agent(Base):
    """Зарегистрированный edge-агент и его логическая камера."""
    __tablename__ = "agents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    household_id: Mapped[str] = mapped_column(ForeignKey("households.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    camera_id: Mapped[str] = mapped_column(String(255), nullable=False)
    software_version: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AccessToken(Base):
    """Bearer token в виде HMAC hash и его владелец (mobile или agent)."""
    __tablename__ = "access_tokens"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    principal_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AgentStatus(Base):
    """Последний heartbeat агента; это snapshot, а не история телеметрии."""
    __tablename__ = "agent_statuses"

    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True)
    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    agent_online: Mapped[bool] = mapped_column(nullable=False)
    camera_connected: Mapped[bool] = mapped_column(nullable=False)
    stream_active: Mapped[bool] = mapped_column(nullable=False)
    queue_size: Mapped[int] = mapped_column(Integer, nullable=False)
    software_version: Mapped[str] = mapped_column(String(128), nullable=False)
    last_frame_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MediaAsset(Base):
    """Metadata immutable JPEG/MP4, чьи байты лежат по ``storage_key``.

    Unique ``(command_id, kind)`` делает upload клипа идемпотентным: повторная
    передача той же команды не может создать второй clip asset.
    """
    __tablename__ = "media_assets"
    __table_args__ = (UniqueConstraint("command_id", "kind", name="uq_media_assets_command_kind"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    event_id: Mapped[str | None] = mapped_column(String(36), index=True)
    command_id: Mapped[str | None] = mapped_column(String(36), index=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class CapturedFrame(Base):
    """JPEG-кадр агента и итоговый ML JSON, если задача уже завершена."""
    __tablename__ = "captured_frames"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    media_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id", ondelete="CASCADE"), nullable=False, unique=True)
    camera_id: Mapped[str] = mapped_column(String(255), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    analysis_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)


class MlJob(Base):
    """Ровно одна ML-задача на frame; статусом управляет durable queue."""
    __tablename__ = "ml_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    frame_id: Mapped[str] = mapped_column(ForeignKey("captured_frames.id", ondelete="CASCADE"), nullable=False, unique=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AgentMlLease(Base):
    """Эксклюзивное истекающее владение упорядоченным ML-потоком агента.

    Lease живёт отдельно от ``MlJob``: worker удерживает поток агента между
    задачами, поэтому его in-memory tracking history не смешивается с другим
    процессом. ``expires_at`` возвращает работу очереди после падения worker.
    """

    __tablename__ = "agent_ml_leases"

    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True)
    worker_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class FallEvent(Base):
    """Подтверждённое падение одного frame и необязательная ссылка на clip."""
    __tablename__ = "fall_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    frame_id: Mapped[str] = mapped_column(ForeignKey("captured_frames.id", ondelete="CASCADE"), nullable=False, unique=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    analysis_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    clip_media_id: Mapped[str | None] = mapped_column(String(36))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AgentCommand(Base):
    """Команда server → agent с durable delivery/ACK status и результатом."""
    __tablename__ = "agent_commands"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    event_id: Mapped[str | None] = mapped_column(ForeignKey("fall_events.id", ondelete="SET NULL"), index=True)
    type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error_code: Mapped[str | None] = mapped_column(String(128))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Zone(Base):
    """Критическая зона — место на кадре камеры агента.

    Зона описывает только «где»: контур в долях ширины и высоты кадра,
    название и кадр разметки. Условия тревоги («сразу», «дольше…», «ушёл и
    не вернулся…») лежат отдельно в ``ZoneRule``: на одном месте их может быть
    несколько. Удаление мягкое (``deleted_at``): прошлые события сохраняют
    ссылку на зону, а их карточки используют собственный снимок.
    """
    __tablename__ = "zones"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    # Копия ``Agent.camera_id`` на момент создания: аналитика читает зоны без join.
    camera_id: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    template: Mapped[str] = mapped_column(String(32), nullable=False)
    polygon_json: Mapped[list[list[float]]] = mapped_column(JSON, nullable=False)
    reference_media_id: Mapped[str | None] = mapped_column(ForeignKey("media_assets.id", ondelete="SET NULL"))
    # Начало последнего визита: человек пробыл в зоне не меньше
    # ``ml.zones.visit_min_seconds`` (по умолчанию 20 с).
    last_visit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ZoneRule(Base):
    """Условие тревоги для зоны. У одной зоны может быть несколько условий.

    Worker ведёт отдельное состояние для каждого условия, поэтому «сразу при
    входе» и «дольше 10 минут» на одном месте срабатывают независимо.
    """
    __tablename__ = "zone_rules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), nullable=False, index=True)
    trigger_type: Mapped[str] = mapped_column(String(16), nullable=False)
    trigger_seconds: Mapped[int | None] = mapped_column(Integer)
    schedule_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    # Снимок рабочего состояния условия: пребывание и таймер для «сразу»,
    # «дольше…», «ушёл и не вернулся…» или ход проверки «не посетил». Worker
    # пишет его при значимом изменении и не реже раза в
    # ``ml.zones.state_checkpoint_seconds`` и продолжает с него после
    # перезапуска. Изменение условия через API очищает снимок.
    state_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ZoneSettings(Base):
    """Общие для всех зон агента настройки и счётчик изменений.

    ``timezone`` — часовой пояс дома: по нему считаются часы в расписаниях
    условий, кто бы и откуда их ни настраивал. ``None`` — используется
    ``zones.default_timezone`` из конфигурации сервера. ``zones_version``
    растёт при любом изменении зон и условий агента.
    """
    __tablename__ = "zone_settings"

    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True)
    timezone: Mapped[str | None] = mapped_column(String(64))
    zones_version: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ZoneEvent(Base):
    """Событие критической зоны, созданное worker по одному кадру.

    Unique ``(frame_id, rule_id)`` делает повторную обработку кадра
    идемпотентной. ``zone_snapshot_json`` фиксирует имя, контур и условие на
    момент события.
    """
    __tablename__ = "zone_events"
    __table_args__ = (UniqueConstraint("frame_id", "rule_id", name="uq_zone_events_frame_rule"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), nullable=False, index=True)
    rule_id: Mapped[str] = mapped_column(ForeignKey("zone_rules.id", ondelete="CASCADE"), nullable=False, index=True)
    # ``SET NULL``: удаление старых кадров не стирает историю зон —
    # карточке события хватает ``zone_snapshot_json``.
    frame_id: Mapped[str | None] = mapped_column(ForeignKey("captured_frames.id", ondelete="SET NULL"), index=True)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    occupied_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    left_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Проверенный промежуток для «не посетил в окне», «не посещал N дней»
    # и «не удалось проверить».
    period_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    zone_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    analysis_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
