"""Точка композиции и запуска API-процесса сервера.

Здесь разрешено соединять инфраструктуру с application-service. В остальных
модулях зависимости передаются явно, поэтому ни API, ни worker не знают, как
создаются PostgreSQL engine, filesystem storage и секреты установки.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from contextlib import suppress
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from terentiy_server.application.api import create_http_app
from terentiy_server.application.installations import InstallationCodeRegistry
from terentiy_server.application.agents import SqlAlchemyAgentService
from terentiy_server.application.identity import SqlAlchemyIdentityService
from terentiy_server.application.mobile import SqlAlchemyMobileService
from terentiy_server.application.ml_queue import SqlAlchemyMlQueueService
from terentiy_server.application.zones import SqlAlchemyZoneFrameService, SqlAlchemyZoneService
from terentiy_server.application.zone_view import ZoneViewTracker
from terentiy_server.application.monitoring import DetectionLossWatchdog, ZoneMonitoringProcessor
from terentiy_server.application.notifications import MobileNotificationService
from terentiy_server.application.frame_cleanup import FrameCleanupService
from terentiy_server.application.service_interfaces import PeriodicService
from terentiy_server.application.service_interfaces import AgentService, IdentityService, MlQueueService, MobileService, ZoneService
from terentiy_server.config.settings import ServerSettings, config_path_from_environment
from terentiy_server.diagnostics.logging_setup import configure_logging
from terentiy_server.persistence.database import check_database, create_database_engine, create_session_factory
from terentiy_server.persistence.storage import FileSystemMediaStorage
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork


LOGGER = logging.getLogger(__name__)


def _build_infrastructure(
    config_path: str | Path, process_name: str
) -> tuple[ServerSettings, Engine, sessionmaker[Session], FileSystemMediaStorage]:
    """Собрать общую для API и worker инфраструктуру из одного TOML.

    Результат не содержит бизнес-сервисов: это позволяет двум независимым
    процессам иметь одинаковые DB/storage settings, но разные ответственности.
    """
    settings = ServerSettings.from_file(config_path)
    configure_logging(
        settings.logging.level,
        process_name=process_name,
        console=settings.logging.console,
        file_path=settings.logging.file_path_for(process_name),
        max_bytes=settings.logging.max_bytes,
        backup_count=settings.logging.backup_count,
    )
    engine = create_database_engine(settings.database)
    sessions = create_session_factory(engine)
    storage = FileSystemMediaStorage(settings.storage.root_directory)
    return settings, engine, sessions, storage


def build_api_components(
    config_path: str | Path,
) -> tuple[ServerSettings, Engine, IdentityService, AgentService, MobileService, ZoneService, MobileNotificationService]:
    """Собрать только сервисы HTTP-процесса; ML worker здесь не создаётся."""
    settings, engine, sessions, storage = _build_infrastructure(config_path, "SERVER")
    uows = lambda: SqlAlchemyUnitOfWork(sessions)
    identity = SqlAlchemyIdentityService(uows, InstallationCodeRegistry.from_file(settings.installation_codes.path), settings.security)
    return settings, engine, identity, SqlAlchemyAgentService(uows, storage, settings.http), SqlAlchemyMobileService(uows, storage, settings.http), SqlAlchemyZoneService(uows, settings.zones, settings.http), MobileNotificationService(uows)


def build_worker_components(config_path: str | Path, worker_id: str) -> tuple[ServerSettings, Engine, MlQueueService]:
    """Собрать только durable queue для worker с его уникальным owner ID.

    ``worker_id`` записывается в lease: по нему очередь отличает владельца
    упорядоченного потока кадров агента от остальных worker-процессов.
    """
    settings, engine, sessions, storage = _build_infrastructure(config_path, "WORKER")
    return settings, engine, SqlAlchemyMlQueueService(lambda: SqlAlchemyUnitOfWork(sessions), storage, settings.worker, settings.clips, worker_id, SqlAlchemyZoneFrameService(settings.zones), ZoneMonitoringProcessor(settings.monitoring, ZoneViewTracker(storage, settings.monitoring)))


def create_app(config_path: str | Path | None = None) -> FastAPI:
    """Собрать production ASGI-приложение для Uvicorn или другого ASGI-host.

    Shutdown hook закрывает пул PostgreSQL после завершения ASGI lifecycle.
    ``app.state`` хранит только инфраструктурные объекты для host/диагностики;
    endpoints получают сервисы через замыкание ``create_http_app``.
    """
    settings, engine, identity, agents, mobile, zones, notifications = build_api_components(config_path or config_path_from_environment())
    app = create_http_app(identity, agents, mobile, zones, lambda: check_database(create_session_factory(engine)), notifications)
    watchdog = DetectionLossWatchdog(lambda: SqlAlchemyUnitOfWork(create_session_factory(engine)), settings.monitoring)
    cleanup = FrameCleanupService(lambda: SqlAlchemyUnitOfWork(create_session_factory(engine)), FileSystemMediaStorage(settings.storage.root_directory), settings.frame_cleanup)
    app.state.settings = settings
    app.state.engine = engine

    @app.on_event("shutdown")
    async def dispose_engine() -> None:
        app.state.monitoring_stop.set()
        await asyncio.gather(app.state.monitoring_task, app.state.cleanup_task)
        LOGGER.info("HTTP API stopping")
        engine.dispose()

    @app.on_event("startup")
    async def log_startup() -> None:
        app.state.monitoring_stop = asyncio.Event()
        app.state.monitoring_task = asyncio.create_task(_watch_cameras(watchdog, app.state.monitoring_stop))
        app.state.cleanup_task = asyncio.create_task(_watch_cameras(cleanup, app.state.monitoring_stop, settings.frame_cleanup.interval_seconds))
        LOGGER.info("HTTP API started | host=%s | port=%s", settings.http.host, settings.http.port)

    return app


async def _watch_cameras(watchdog: PeriodicService, stop: asyncio.Event, interval: float = 1) -> None:
    while not stop.is_set():
        try:
            await asyncio.to_thread(watchdog.tick)
        except Exception:
            LOGGER.exception("Camera monitoring watchdog failed; retrying")
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval)


def run(config_path: str | Path | None = None) -> None:
    """Запустить ту же ASGI-фабрику через встроенный Uvicorn.

    Цепочка console script: ``terentiy-server -> main -> run -> create_app ->
    uvicorn.run``. Отдельной альтернативной сборки приложения здесь нет.
    """
    app = create_app(config_path)
    settings: ServerSettings = app.state.settings
    LOGGER.info("HTTP API starting | host=%s | port=%s", settings.http.host, settings.http.port)
    uvicorn.run(
        app,
        host=settings.http.host,
        port=settings.http.port,
        log_config=None,
        access_log=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Terentiy server API")
    parser.add_argument("--config", type=Path, default=config_path_from_environment())
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
