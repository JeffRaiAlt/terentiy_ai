"""Общие примитивы application layer, не принадлежащие конкретному use-case."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from uuid import UUID


class RetryableDatabaseError(RuntimeError):
    """A transaction was rolled back and may be retried after a short delay."""


class ServiceError(RuntimeError):
    """Стабильная application-ошибка, преобразуемая HTTP-адаптером."""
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
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError, AttributeError) as error:
        raise ServiceError(422, "invalid_request", f"{field} must be a UUID") from error


def parse_multipart_metadata(value: str) -> dict[str, Any]:
    try:
        result = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ServiceError(422, "invalid_metadata", "metadata must be a JSON object") from error
    if not isinstance(result, dict):
        raise ServiceError(422, "invalid_metadata", "metadata must be a JSON object")
    return result
