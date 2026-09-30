"""HTTP client for the versioned server API; it has no server-code imports."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)


class ApiError(RuntimeError):
    """A transport or application error returned by the server API."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class HttpClient:
    base_url: str
    timeout_seconds: float

    def request_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
        *,
        token: str | None = None,
        query: Mapping[str, str | int] | None = None,
    ) -> dict[str, Any]:
        """Make a JSON request and decode its object response."""
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        return self._send(method, path, payload, headers, token=token, query=query)

    def request_multipart(
        self,
        method: str,
        path: str,
        fields: Mapping[str, str],
        *,
        file_field: str,
        filename: str,
        content_type: str,
        content: bytes,
        token: str,
    ) -> dict[str, Any]:
        """Upload one binary file and textual metadata as multipart/form-data."""
        boundary = f"----terentiy-{uuid.uuid4().hex}"
        chunks: list[bytes] = []
        for name, value in fields.items():
            chunks.extend((
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                str(value).encode("utf-8"),
                b"\r\n",
            ))
        chunks.extend((
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; name="{file_field}"; '
                f'filename="{filename}"\r\n'
            ).encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            content,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ))
        return self._send(
            method,
            path,
            b"".join(chunks),
            {"Accept": "application/json", "Content-Type": f"multipart/form-data; boundary={boundary}"},
            token=token,
        )

    def _send(
        self,
        method: str,
        path: str,
        payload: bytes | None,
        headers: dict[str, str],
        *,
        token: str | None,
        query: Mapping[str, str | int] | None = None,
    ) -> dict[str, Any]:
        if token:
            headers["Authorization"] = f"Bearer {token}"
        url = self.base_url + path
        if query:
            url += "?" + urlencode(query)
        request = Request(url, data=payload, method=method, headers=headers)
        LOGGER.debug("HTTP request | method=%s | path=%s | bytes=%s", method, path, len(payload or b""))
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read()
                return json.loads(raw) if raw else {}
        except HTTPError as error:
            try:
                detail = json.loads(error.read())
            except (json.JSONDecodeError, UnicodeDecodeError):
                detail = {"code": "http_error", "message": str(error)}
            raise ApiError(
                error.code,
                str(detail.get("code", "http_error")),
                str(detail.get("message", str(error))),
            ) from error
        except URLError as error:
            raise ApiError(0, "connection_error", str(error.reason)) from error


class BackendClient:
    """Typed client for the agent portion of the Terentiy HTTP contract."""

    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self.http = HttpClient(base_url, timeout_seconds)

    def activate(
        self, *, agent_name: str, camera_id: str, software_version: str, installation_code: str
    ) -> dict[str, Any]:
        return self.http.request_json(
            "POST",
            "/api/v1/agents/activate",
            {
                "agent_name": agent_name,
                "camera_id": camera_id,
                "software_version": software_version,
                "installation_code": installation_code,
            },
        )

    def report_status(
        self, agent_id: str, token: str, status: Mapping[str, Any]
    ) -> dict[str, Any]:
        return self.http.request_json(
            "PUT", f"/api/v1/agents/{agent_id}/status", status, token=token
        )

    def upload_frame(
        self,
        agent_id: str,
        token: str,
        metadata: Mapping[str, Any],
        jpeg: bytes,
    ) -> dict[str, Any]:
        return self.http.request_multipart(
            "POST",
            f"/api/v1/agents/{agent_id}/frames",
            {"metadata": json.dumps(metadata, separators=(",", ":"))},
            file_field="image",
            filename=f"{metadata['frame_id']}.jpg",
            content_type="image/jpeg",
            content=jpeg,
            token=token,
        )

    def poll_commands(self, agent_id: str, token: str, limit: int) -> list[dict[str, Any]]:
        response = self.http.request_json(
            "GET",
            f"/api/v1/agents/{agent_id}/commands",
            token=token,
            query={"limit": limit},
        )
        items = response.get("items", [])
        if not isinstance(items, list):
            raise ApiError(500, "invalid_response", "commands response must contain an items list")
        return [item for item in items if isinstance(item, dict)]

    def acknowledge_command(
        self,
        agent_id: str,
        token: str,
        command_id: str,
        *,
        status: str,
        result: Mapping[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"status": status}
        if result is not None:
            payload["result"] = dict(result)
        if error_code is not None:
            payload["error_code"] = error_code
        if error_message is not None:
            payload["error_message"] = error_message
        return self.http.request_json(
            "POST",
            f"/api/v1/agents/{agent_id}/commands/{command_id}/ack",
            payload,
            token=token,
        )

    def upload_clip(
        self,
        agent_id: str,
        token: str,
        metadata: Mapping[str, Any],
        content: bytes,
    ) -> dict[str, Any]:
        return self.http.request_multipart(
            "POST",
            f"/api/v1/agents/{agent_id}/clips",
            {"metadata": json.dumps(metadata, separators=(",", ":"))},
            file_field="clip",
            filename=f"{metadata['command_id']}.mp4",
            content_type="video/mp4",
            content=content,
            token=token,
        )
