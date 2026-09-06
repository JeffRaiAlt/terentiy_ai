from __future__ import annotations

from typing import Any

from terentiy.common.http_client import JsonHttpClient


class MobileClient:
    """Клиент пользовательского API для CLI-эмулятора приложения."""

    def __init__(self, server_url: str, device_id: str) -> None:
        """Создать клиент без пользовательской сессии."""
        self.http = JsonHttpClient(server_url)
        self.device_id = device_id
        self.token: str | None = None

    def activate(self, installation_code: str, pin: str) -> None:
        """Привязать это приложение к установке и задать его PIN."""
        result = self.http.request("POST", "/api/v1/mobile/activate", {"installation_code": installation_code, "device_id": self.device_id, "pin": pin})
        self.token = result["access_token"]

    def login(self, pin: str) -> None:
        """Войти на уже активированном устройстве по его локальному PIN."""
        result = self.http.request("POST", "/api/v1/mobile/login", {"device_id": self.device_id, "pin": pin})
        self.token = result["access_token"]

    def agents(self) -> list[dict[str, Any]]:
        """Получить связанные агенты и их последние технические статусы."""
        return self.http.request("GET", "/api/v1/agents", token=self._token())["items"]

    def latest_image(self, agent_id: str | None = None) -> dict[str, Any]:
        """Получить последнюю пару YOLO/motion единственного либо указанного агента."""
        if agent_id is None:
            agents = self.agents()
            if not agents:
                raise RuntimeError("К учетной записи не привязан агент")
            if len(agents) > 1:
                raise RuntimeError("Привязано несколько агентов; укажите agent_id")
            agent_id = str(agents[0]["id"])
        return self.http.request(
            "GET", f"/api/v1/agents/{agent_id}/latest-image", token=self._token()
        )

    def _token(self) -> str:
        """Вернуть token активной сессии или потребовать предварительный login."""
        if not self.token:
            raise RuntimeError("Run login first")
        return self.token
