"""Независимые от storage DTO для обмена application-сервисов с media adapter."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StoredMedia:
    """Результат записи immutable media, достаточный для создания media asset."""

    storage_key: str
    byte_size: int
    sha256: str
