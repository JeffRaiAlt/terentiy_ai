"""Small standard-library HTTP adapter for the public Terentiy API."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ApiError(RuntimeError):
    """A stable error returned by the Terentiy server or its transport."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class RawResponse:
    content: bytes
    content_type: str


class JsonHttpClient:
    """HTTP client intentionally unaware of agent/server implementation code."""

    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        token: str | None = None,
        query: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        response = self._request(method, path, payload, token=token, query=query)
        try:
            result = json.loads(response.content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ApiError(502, "invalid_server_response", "Server returned invalid JSON") from error
        if not isinstance(result, dict):
            raise ApiError(502, "invalid_server_response", "Server JSON response must be an object")
        return result

    def request_bytes(self, path: str, *, token: str) -> RawResponse:
        return self._request("GET", path, token=token)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        token: str | None = None,
        query: dict[str, str] | None = None,
    ) -> RawResponse:
        query_string = f"?{urlencode(query)}" if query else ""
        url = f"{self.base_url}{path}{query_string}"
        content = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(url, data=content, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return RawResponse(
                    content=response.read(),
                    content_type=response.headers.get_content_type(),
                )
        except HTTPError as error:
            body = error.read()
            code, message = self._error_payload(body, error.reason)
            raise ApiError(error.code, code, message) from error
        except URLError as error:
            raise ApiError(0, "network_error", f"Unable to reach server: {error.reason}") from error

    @staticmethod
    def _error_payload(body: bytes, fallback: object) -> tuple[str, str]:
        try:
            value = json.loads(body.decode("utf-8"))
            if isinstance(value, dict):
                return str(value.get("code", "http_error")), str(value.get("message", fallback))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        return "http_error", str(fallback)
