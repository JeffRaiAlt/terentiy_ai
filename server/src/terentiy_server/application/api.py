"""HTTP-адаптер публичного контракта сервера.

Модуль намеренно не содержит SQL и ML-логику. FastAPI валидирует форму запроса,
аутентифицирует caller и передаёт данные узким application-service. Обратное
преобразование ``ServiceError`` в стабильный HTTP-ответ также находится здесь.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from terentiy_server.domain.types import PrincipalType
from terentiy_server.application.common import ServiceError, parse_multipart_metadata
from terentiy_server.application.common import RetryableDatabaseError
from terentiy_server.application.common import parse_uuid
from terentiy_server.diagnostics.frame_context import frame_context
from terentiy_server.application.service_interfaces import AgentService, IdentityService, MobileService, NotificationService, ZoneService


class MobileActivationRequest(BaseModel):
    """Тело одноразовой активации мобильного устройства."""
    installation_code: str
    device_id: str
    pin: str = Field(pattern=r"^\d{6}$")


class MobileLoginRequest(BaseModel):
    """Тело входа уже активированного мобильного устройства."""
    device_id: str
    pin: str = Field(pattern=r"^\d{6}$")


class AgentActivationRequest(BaseModel):
    """Метаданные edge-агента, создаваемого для installation code."""
    installation_code: str
    agent_name: str
    camera_id: str
    software_version: str


class CommandAcknowledgement(BaseModel):
    """Результат исполнения команды, который агент возвращает при polling."""
    status: str
    result: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None


def create_http_app(
    identity: IdentityService,
    agents: AgentService,
    mobile: MobileService,
    zones: ZoneService,
    database_ready: Callable[[], bool],
    notifications: NotificationService,
) -> FastAPI:
    """Собрать HTTP-приложение из уже созданных сервисов.

    Вызывающая composition root передаёт готовые зависимости. Благодаря этому
    адаптер не создаёт engine, storage или модели сам и одинаково работает под
    Uvicorn, тестовым ASGI-клиентом и другим ASGI-host.
    """
    app = FastAPI(title="Terentiy Server API", version="1.0.0")
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(RetryableDatabaseError)
    async def database_busy_handler(_request: Request, _error: RetryableDatabaseError) -> JSONResponse:
        return JSONResponse(status_code=503, headers={"Retry-After": "1"}, content={"code": "database_busy", "message": "Temporary database failure; retry the request"})

    @app.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, error: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=error.status,
            content={"code": error.code, "message": str(error)},
        )

    def current_identity() -> IdentityService:
        return identity

    def principal(
        expected_type: PrincipalType,
        credentials: HTTPAuthorizationCredentials | None,
        current: IdentityService,
    ) -> str:
        """Проверить bearer token и вернуть ID principal требуемого типа."""
        if credentials is None:
            raise ServiceError(401, "unauthorized", "Valid bearer token required")
        return current.authenticate(credentials.credentials, expected_type)

    def mobile_principal(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
        current: IdentityService = Depends(current_identity),
    ) -> str:
        return principal(PrincipalType.MOBILE, credentials, current)

    def agent_principal(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
        current: IdentityService = Depends(current_identity),
    ) -> str:
        return principal(PrincipalType.AGENT, credentials, current)

    def own_agent(agent_id: str, principal_id: str = Depends(agent_principal)) -> str:
        """Не дать агенту прочитать или изменить ресурсы другого agent_id."""
        if principal_id != agent_id:
            raise ServiceError(403, "forbidden", "An agent can access only its own resources")
        return principal_id

    async def read_limited(upload: UploadFile, maximum_mb: int, kind: str) -> bytes:
        """Прочитать multipart-файл с лимитом, не позволяя загрузить лишний MB.

        Читаем лимит плюс один байт: так размер проверяется до передачи данных
        сервису и не требуется доверять ``Content-Length`` от клиента.
        """
        content = await upload.read(maximum_mb * 1024 * 1024 + 1)
        if len(content) > maximum_mb * 1024 * 1024:
            raise ServiceError(413, f"{kind}_too_large", f"{kind.capitalize()} exceeds configured size limit")
        return content

    @app.get("/health")
    def health() -> JSONResponse:
        # Health проверяет доступность именно БД: без неё API не может принять
        # кадр атомарно вместе с media metadata и MlJob.
        if not database_ready():
            return JSONResponse(status_code=503, content={"status": "degraded", "database": "unavailable"})
        return JSONResponse(content={"status": "ok", "database": "ok"})

    @app.post("/api/v1/mobile/activate", status_code=201)
    def activate_mobile(
        body: MobileActivationRequest,
    ) -> dict[str, str]:
        return identity.activate_mobile(body.model_dump())

    @app.post("/api/v1/mobile/login")
    def login_mobile(
        body: MobileLoginRequest,
    ) -> dict[str, str]:
        return identity.login_mobile(body.model_dump())

    @app.post("/api/v1/agents/activate", status_code=201)
    def activate_agent(
        body: AgentActivationRequest,
    ) -> dict[str, str]:
        return identity.activate_agent(body.model_dump())

    @app.put("/api/v1/agents/{agent_id}/status")
    def update_status(
        agent_id: str,
        body: dict[str, Any],
        _principal: str = Depends(own_agent),
    ) -> dict[str, str]:
        return agents.update_status(agent_id, body)

    @app.post("/api/v1/agents/{agent_id}/frames", status_code=202)
    async def ingest_frame(
        agent_id: str,
        metadata: Annotated[str, Form()],
        image: Annotated[UploadFile, File()],
        _principal: str = Depends(own_agent),
    ) -> dict[str, Any]:
        # Binary multipart и JSON metadata разделены сознательно: JPEG не
        # кодируется base64 и не расходует память на лишнюю копию JSON.
        parsed = parse_multipart_metadata(metadata)
        frame_id = parse_uuid(parsed.get("frame_id"), "frame_id")
        with frame_context(frame_id):
            logger = logging.getLogger(__name__)
            logger.info("Frame upload reading | frame_id=%s | agent_id=%s", frame_id, agent_id)
            try:
                content = await read_limited(image, agents.http.max_frame_size_mb, "frame")
                result = agents.ingest_frame(agent_id, parsed, content)
            except Exception:
                logger.exception("Frame upload failed | frame_id=%s | agent_id=%s", frame_id, agent_id)
                raise
            logger.info("Frame accepted | frame_id=%s | job_id=%s | idempotent=%s", frame_id, result["job_id"], result["idempotent"])
            return result

    @app.get("/api/v1/agents/{agent_id}/commands")
    def poll_commands(
        agent_id: str,
        limit: int = 20,
        _principal: str = Depends(own_agent),
    ) -> dict[str, list[dict[str, Any]]]:
        return agents.poll_commands(agent_id, limit)

    @app.post("/api/v1/agents/{agent_id}/commands/{command_id}/ack")
    def acknowledge_command(
        agent_id: str,
        command_id: str,
        body: CommandAcknowledgement,
        _principal: str = Depends(own_agent),
    ) -> dict[str, Any]:
        return agents.acknowledge_command(agent_id, command_id, body.model_dump(exclude_none=True))

    @app.post("/api/v1/agents/{agent_id}/clips", status_code=202)
    async def ingest_clip(
        agent_id: str,
        metadata: Annotated[str, Form()],
        clip: Annotated[UploadFile, File()],
        _principal: str = Depends(own_agent),
    ) -> dict[str, Any]:
        # Для MP4 используется отдельный лимит: клип ожидаемо существенно больше
        # JPEG, но всё равно не должен быть неограниченной загрузкой.
        content = await read_limited(clip, agents.http.max_clip_size_mb, "clip")
        return agents.ingest_clip(agent_id, parse_multipart_metadata(metadata), content)

    @app.get("/api/v1/agents")
    def list_agents(
        mobile_id: str = Depends(mobile_principal),
    ) -> dict[str, list[dict[str, Any]]]:
        return mobile.list_agents(mobile_id)

    @app.get("/api/v1/events")
    def list_events(
        agent_id: str | None = None,
        mobile_id: str = Depends(mobile_principal),
    ) -> dict[str, list[dict[str, Any]]]:
        return mobile.list_fall_events(mobile_id, agent_id)

    @app.get("/api/v1/agents/{agent_id}/cameras/{camera_id}/current-frame")
    def current_frame(
        agent_id: str,
        camera_id: str,
        latest: bool = False,
        mobile_id: str = Depends(mobile_principal),
    ) -> dict[str, Any]:
        return mobile.current_frame(mobile_id, agent_id, camera_id, latest=latest)

    @app.get("/api/v1/mobile/events")
    def pending_events(limit: int = 100, mobile_id: str = Depends(mobile_principal)) -> JSONResponse:
        return JSONResponse(content=notifications.pending(mobile_id, limit), headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/mobile/events/{event_id}/acknowledgement", status_code=204)
    def acknowledge_event(event_id: str, mobile_id: str = Depends(mobile_principal)) -> Response:
        notifications.acknowledge(mobile_id, event_id)
        return Response(status_code=204)

    @app.get("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones")
    def list_zones(agent_id: str, camera_id: str, mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.list_zones(mobile_id, agent_id, camera_id)

    @app.post("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones", status_code=201)
    def create_zone(agent_id: str, camera_id: str, body: dict[str, Any], mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.create_zone(mobile_id, agent_id, camera_id, body)

    @app.get("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}")
    def get_zone(agent_id: str, camera_id: str, zone_id: str, mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.get_zone(mobile_id, agent_id, camera_id, zone_id)

    @app.put("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}")
    def update_zone(agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any], mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.update_zone(mobile_id, agent_id, camera_id, zone_id, body)

    @app.patch("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}")
    def patch_zone(agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any], mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.patch_zone(mobile_id, agent_id, camera_id, zone_id, body)

    @app.post("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/monitoring/enable")
    def enable_zone_monitoring(agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any], mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.enable_monitoring(mobile_id, agent_id, camera_id, zone_id, body)

    @app.post("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/monitoring/disable")
    def disable_zone_monitoring(agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any], mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.disable_monitoring(mobile_id, agent_id, camera_id, zone_id, body)

    @app.delete("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}", status_code=204)
    def delete_zone(agent_id: str, camera_id: str, zone_id: str, mobile_id: str = Depends(mobile_principal)) -> Response:
        zones.delete_zone(mobile_id, agent_id, camera_id, zone_id)
        return Response(status_code=204)

    @app.post("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/binding-sessions", status_code=201)
    def start_zone_binding(agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any], mobile_id: str = Depends(mobile_principal)) -> JSONResponse:
        result = zones.start_binding(mobile_id, agent_id, camera_id, zone_id, body)
        location = f"/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/binding-sessions/{result['binding_session_id']}"
        return JSONResponse(status_code=201, headers={"Location": location}, content=result)

    @app.get("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/binding-sessions/{binding_session_id}")
    def get_zone_binding(agent_id: str, camera_id: str, zone_id: str, binding_session_id: str, mobile_id: str = Depends(mobile_principal)) -> dict[str, Any]:
        return zones.get_binding(mobile_id, agent_id, camera_id, zone_id, binding_session_id)

    @app.delete("/api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/binding-sessions/{binding_session_id}", status_code=204)
    def cancel_zone_binding(agent_id: str, camera_id: str, zone_id: str, binding_session_id: str, mobile_id: str = Depends(mobile_principal)) -> Response:
        zones.cancel_binding(mobile_id, agent_id, camera_id, zone_id, binding_session_id)
        return Response(status_code=204)

    @app.get("/api/v1/media/{media_id}")
    def get_media(
        media_id: str,
        mobile_id: str = Depends(mobile_principal),
    ) -> Response:
        content, content_type = mobile.read_media(mobile_id, media_id)
        return Response(content=content, media_type=content_type)

    return app
