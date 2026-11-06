"""ORM-сущности критических зон и server-side binding."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint, false
from sqlalchemy.orm import Mapped, mapped_column

from terentiy_server.persistence.entities.base import Base


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(40), nullable=False)
    polygon_json: Mapped[list[list[float]]] = mapped_column(JSON, nullable=False)
    reference_frame_id: Mapped[str] = mapped_column(String(36), nullable=False)
    reference_media_id: Mapped[str] = mapped_column(String(36), nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # enabled — пользовательский переключатель зоны. revision меняется при любой
    # правке зоны (optimistic lock для PATCH); version — только при смене разметки.
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    enabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ZoneRule(Base):
    """Условие тревоги зоны: вход или выход, круглосуточно или в ежедневный промежуток."""

    __tablename__ = "zone_rules"
    __table_args__ = (
        UniqueConstraint("zone_id", "position", name="uq_zone_rules_position"),
        CheckConstraint("trigger_kind IN ('enter', 'exit')", name="ck_zone_rules_trigger"),
        CheckConstraint("hold_seconds >= 0", name="ck_zone_rules_hold_seconds"),
        CheckConstraint(
            "(active_from IS NULL AND active_to IS NULL AND time_zone IS NULL)"
            " OR (active_from IS NOT NULL AND active_to IS NOT NULL AND time_zone IS NOT NULL AND active_from <> active_to)",
            name="ck_zone_rules_schedule",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    trigger_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    active_from: Mapped[str | None] = mapped_column(String(5))
    active_to: Mapped[str | None] = mapped_column(String(5))
    time_zone: Mapped[str | None] = mapped_column(String(64))
    hold_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")


class ZoneBinding(Base):
    __tablename__ = "zone_bindings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    zone_version: Mapped[int] = mapped_column(Integer, nullable=False)
    bound_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    validated_frame_id: Mapped[str] = mapped_column(String(36), nullable=False)
    accepted_observations: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluator_version: Mapped[str] = mapped_column(String(64), nullable=False)


class ZoneBindingSession(Base):
    __tablename__ = "zone_binding_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), nullable=False, index=True)
    zone_version: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    required_observations: Mapped[int] = mapped_column(Integer, nullable=False)
    accepted_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_frame_captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_observation_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    saw_frame: Mapped[bool] = mapped_column(nullable=False, default=False)
    saw_person: Mapped[bool] = mapped_column(nullable=False, default=False)
    saw_support_point: Mapped[bool] = mapped_column(nullable=False, default=False)
    binding_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("zone_bindings.id", ondelete="SET NULL"), index=True)
    failure_code: Mapped[str | None] = mapped_column(String(64))
    failure_message: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
