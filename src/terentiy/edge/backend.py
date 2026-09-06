from __future__ import annotations

from typing import Any

from terentiy.common.http_client import JsonHttpClient


class BackendClient:
    """Прикладной клиент API, используемый только локальным агентом."""

    def __init__(self, server_url: str) -> None:
        """Создать клиент относительно базового URL backend."""
        self.http = JsonHttpClient(server_url)

    def activate(self, agent_name: str, camera_id: str, software_version: str, installation_code: str) -> dict[str, Any]:
        """Активировать агент заранее прошитым кодом его установки."""
        return self.http.request("POST", "/api/v1/agents/activate", {
            "agent_name": agent_name, "camera_id": camera_id, "software_version": software_version, "installation_code": installation_code,
        })

    def report_status(self, agent_id: str, device_token: str, status: dict[str, Any]) -> dict[str, Any]:
        """Передать heartbeat и техническое состояние агента на backend."""
        return self.http.request("PUT", f"/api/v1/agents/{agent_id}/status", status, token=device_token)

    def upload_latest_image(
        self, agent_id: str, device_token: str, image: dict[str, Any],
    ) -> dict[str, Any]:
        """Передать последний успешно обработанный ML-кадр в память backend."""
        return self.http.request(
            "PUT", f"/api/v1/agents/{agent_id}/latest-image", image, token=device_token
        )
