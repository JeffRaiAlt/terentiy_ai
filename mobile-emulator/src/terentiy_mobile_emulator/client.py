"""Typed use cases built exclusively on public mobile API endpoints."""

from __future__ import annotations

from typing import Any

from terentiy_mobile_emulator.http import JsonHttpClient, RawResponse
from terentiy_mobile_emulator.state import MobileSession


class MobileApiClient:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self.http = JsonHttpClient(base_url, timeout_seconds)

    def health(self) -> dict[str, Any]:
        return self.http.request_json("GET", "/health")

    def activate(self, installation_code: str, device_id: str, pin: str) -> MobileSession:
        result = self.http.request_json(
            "POST",
            "/api/v1/mobile/activate",
            {"installation_code": installation_code, "device_id": device_id, "pin": pin},
        )
        return self._session_from_response(result)

    def login(self, device_id: str, pin: str) -> MobileSession:
        result = self.http.request_json(
            "POST", "/api/v1/mobile/login", {"device_id": device_id, "pin": pin}
        )
        return self._session_from_response(result)

    def agents(self, session: MobileSession) -> list[dict[str, Any]]:
        return self._items(self.http.request_json("GET", "/api/v1/agents", token=session.access_token))

    def events(self, session: MobileSession, agent_id: str | None = None) -> list[dict[str, Any]]:
        query = {"agent_id": agent_id} if agent_id else None
        return self._items(
            self.http.request_json("GET", "/api/v1/events", token=session.access_token, query=query)
        )

    def download_media(self, session: MobileSession, media_id: str) -> RawResponse:
        return self.http.request_bytes(f"/api/v1/media/{media_id}", token=session.access_token)

    @staticmethod
    def _session_from_response(value: dict[str, Any]) -> MobileSession:
        token, household_id = value.get("access_token"), value.get("household_id")
        if not isinstance(token, str) or not token or not isinstance(household_id, str) or not household_id:
            raise RuntimeError("Server activation response does not contain a valid mobile session")
        return MobileSession(token, household_id)

    @staticmethod
    def _items(value: dict[str, Any]) -> list[dict[str, Any]]:
        items = value.get("items")
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise RuntimeError("Server response does not contain an items list")
        return items
