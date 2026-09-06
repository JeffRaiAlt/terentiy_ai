from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from terentiy.common.config import LoggingConfig, ServerConfig
from terentiy.common.logging import configure_logging
from terentiy.database.database import SQLiteDatabase
from terentiy.server.dao.sqlite.server_daos import SQLiteServerDaos
from terentiy.server.http import create_http_app
from terentiy.server.installation_codes import InstallationCodeRegistry
from terentiy.server.service import TerentiyService


def run(config_path: str | Path = "config/server.toml") -> None:
    """Run the backend with an explicit config path (convenient for IDE launchers)."""
    configure_logging("SERVER", LoggingConfig.from_file(config_path).level)
    config = ServerConfig.from_file(config_path)
    logger = logging.getLogger(__name__)
    logger.info("Backend starting | database=%s | offline_after=%ss", config.database_path,
                config.agent_offline_after_seconds)
    database = SQLiteDatabase(config.database_path)
    service = TerentiyService(
        SQLiteServerDaos(database),
        InstallationCodeRegistry.load_installation_code_from_file(config.installation_codes_path),
        config.agent_offline_after_seconds
    )
    logger.info("Backend ready | address=http://%s:%s", config.host, config.port)
    try:
        uvicorn.run(create_http_app(service), host=config.host, port=config.port, log_level="warning")
    except KeyboardInterrupt:
        logger.info("Backend stop requested")
    finally:
        database.close()
        logger.info("Backend stopped; database connection closed")


def main() -> None:
    """Разобрать аргументы консольной точки входа и запустить backend."""
    parser = argparse.ArgumentParser(description="Terentiy local backend")
    parser.add_argument("--config", default="config/server.toml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
