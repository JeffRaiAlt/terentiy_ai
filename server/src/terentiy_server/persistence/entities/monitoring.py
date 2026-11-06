"""Durable event log, acknowledgements and transient observation checkpoints."""
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from terentiy_server.persistence.entities.base import Base


class CameraMonitoringState(Base):
    __tablename__ = "camera_monitoring_state"
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True)
    state_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class MonitoringEvent(Base):
    __tablename__ = "monitoring_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    household_id: Mapped[str] = mapped_column(ForeignKey("households.id", ondelete="CASCADE"), nullable=False, index=True)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False)
    camera_id: Mapped[str] = mapped_column(String(255), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class MonitoringAcknowledgement(Base):
    __tablename__ = "monitoring_acknowledgements"
    event_id: Mapped[str] = mapped_column(ForeignKey("monitoring_events.id", ondelete="CASCADE"), primary_key=True)
    mobile_id: Mapped[str] = mapped_column(ForeignKey("mobile_devices.id", ondelete="CASCADE"), primary_key=True)
    acknowledged_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
