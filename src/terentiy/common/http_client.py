from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)


class ApiError(RuntimeError):
    """Ошибка HTTP API с транспортным статусом и стабильным кодом backend."""

    def __init__(self, status: int, code: str, message: str) -> None:
        """Сохранить HTTP-статус, машинный код и сообщение ошибки."""
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass
class JsonHttpClient:
    """Минимальный синхронный JSON-клиент поверх стандартного urllib."""

    base_url: str
    timeout: float = 5.0

    def request(
        self, method: str, path: str, body: dict[str, Any] | None = None,
        token: str | None = None, headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Выполнить HTTP-запрос и вернуть декодированный JSON-объект."""
        payload = None if body is None else json.dumps(body).encode("utf-8")
        request_headers = {"Accept": "application/json"}
        if payload is not None:
            request_headers["Content-Type"] = "application/json"
        if token:
            request_headers["Authorization"] = f"Bearer {token}"
        request_headers.update(headers or {})
        request = Request(self.base_url + path, data=payload, method=method, headers=request_headers)
        LOGGER.debug("HTTP request | method=%s | path=%s | body_bytes=%s", method, path, len(payload or b""))
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                LOGGER.debug(
                    "HTTP response | method=%s | path=%s | status=%s | body_bytes=%s",
                    method, path, response.status, len(raw),
                )
                return json.loads(raw) if raw else {}
        except HTTPError as error:
            try:
                detail = json.loads(error.read())
            except (json.JSONDecodeError, UnicodeDecodeError):
                detail = {"code": "http_error", "message": str(error)}
            LOGGER.warning(
                "HTTP API error | method=%s | path=%s | status=%s | code=%s",
                method, path, error.code, detail.get("code", "http_error"),
            )
            raise ApiError(error.code, detail.get("code", "http_error"), detail.get("message", str(error))) from error
        except URLError as error:
            LOGGER.warning("HTTP connection failed | method=%s | path=%s | reason=%s", method, path, error.reason)
            raise ApiError(0, "connection_error", str(error.reason)) from error
