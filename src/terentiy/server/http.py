"""FastAPI HTTP-адаптер прикладного сервиса."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from terentiy.server.service import ServiceError, TerentiyService


class MobileActivationRequest(BaseModel):
    """Тело первого подключения мобильного приложения к установке."""

    installation_code: str
    device_id: str
    pin: str = Field(pattern=r"^\d{6}$")


class MobileLoginRequest(BaseModel):
    """Тело повторного входа уже активированного мобильного приложения."""

    device_id: str
    pin: str = Field(pattern=r"^\d{6}$")


class AgentActivationRequest(BaseModel):
    """Тело активации агента заранее прошитым кодом установки."""

    installation_code: str
    agent_name: str
    camera_id: str
    software_version: str


def create_http_app(service: TerentiyService) -> FastAPI:
    """Создать ASGI-приложение с явно внедрённым прикладным сервисом."""
    app = FastAPI(title="Terentiy API", version="0.1")
    bearer_scheme = HTTPBearer()

    @app.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, error: ServiceError) -> JSONResponse:
        return JSONResponse(status_code=error.status, content={"code": error.code, "message": str(error)})

    def get_service() -> TerentiyService:
        """Вернуть единственный экземпляр прикладного сервиса приложения."""
        return service

    def principal(
        expected_type: str,
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
        current_service: TerentiyService = Depends(get_service),
    ) -> str:
        """Извлечь bearer-токен и вернуть идентификатор его владельца."""
        return current_service.authenticate(credentials.credentials, expected_type)

    def mobile_principal(
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
        current_service: TerentiyService = Depends(get_service),
    ) -> str:
        return principal("mobile", credentials, current_service)

    def agent_principal(
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
        current_service: TerentiyService = Depends(get_service),
    ) -> str:
        return principal("agent", credentials, current_service)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/mobile/activate", status_code=201)
    def activate_mobile(body: MobileActivationRequest, current_service: TerentiyService = Depends(get_service)) -> dict[str, str]:
        return current_service.activate_mobile(body.model_dump())

    @app.post("/api/v1/mobile/login")
    def login_mobile(body: MobileLoginRequest, current_service: TerentiyService = Depends(get_service)) -> dict[str, str]:
        return current_service.login_mobile(body.model_dump())

    @app.post("/api/v1/agents/activate", status_code=201)
    def activate_agent(body: AgentActivationRequest, current_service: TerentiyService = Depends(get_service)) -> dict[str, str]:
        return current_service.activate_agent(body.model_dump())

    @app.get("/api/v1/agents")
    def list_agents(mobile_id: str = Depends(mobile_principal), current_service: TerentiyService = Depends(get_service)) -> dict[str, Any]:
        return current_service.list_agents(mobile_id)

    @app.put("/api/v1/agents/{agent_id}/status")
    def update_status(agent_id: str, body: dict[str, Any], principal_id: str = Depends(agent_principal), current_service: TerentiyService = Depends(get_service)) -> dict[str, str]:
        if principal_id != agent_id:
            raise HTTPException(403, {"code": "forbidden", "message": "Agent may update only its own status"})
        return current_service.update_status(agent_id, body)

    @app.put("/api/v1/agents/{agent_id}/latest-image")
    def save_latest_image(agent_id: str, body: dict[str, Any], principal_id: str = Depends(agent_principal), current_service: TerentiyService = Depends(get_service)) -> dict[str, str]:
        if principal_id != agent_id:
            raise HTTPException(403, {"code": "forbidden", "message": "Agent may upload only its own image"})
        return current_service.save_latest_image(agent_id, body)

    @app.get("/api/v1/agents/{agent_id}/latest-image")
    def latest_image(agent_id: str, mobile_id: str = Depends(mobile_principal), current_service: TerentiyService = Depends(get_service)) -> dict[str, Any]:
        return current_service.get_latest_image(mobile_id, agent_id)

    return app
