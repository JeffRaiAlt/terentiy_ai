"""Общий declarative base SQLAlchemy persistence-моделей."""
from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Единый metadata registry, используемый Alembic и тестами."""

