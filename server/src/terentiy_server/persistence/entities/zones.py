"""ORM-сущности критических зон и server-side binding."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, Text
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
