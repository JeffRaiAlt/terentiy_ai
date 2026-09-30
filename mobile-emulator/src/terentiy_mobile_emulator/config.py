"""Typed configuration owned solely by the mobile-emulator project."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


_ENV_VALUE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.group("name"), match.group("default")
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(f"Missing required environment variable: {name}")

    return _ENV_VALUE.sub(replace, value)


def _path(config_path: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (config_path.parent / candidate).resolve()


def _positive(value: int | float, name: str, *, zero_allowed: bool = False) -> int | float:
    if value < 0 or (value == 0 and not zero_allowed):
        qualifier = "non-negative" if zero_allowed else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return value


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    console: bool
    file_path: Path | None
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class ServerConfig:
    base_url: str
    request_timeout_seconds: float


@dataclass(frozen=True)
class MobileConfig:
    device_id: str
    installation_code: str


@dataclass(frozen=True)
class StateConfig:
    session_path: Path


@dataclass(frozen=True)
class DownloadConfig:
    directory: Path


@dataclass(frozen=True)
class MobileEmulatorSettings:
    logging: LoggingConfig
    server: ServerConfig
    mobile: MobileConfig
    state: StateConfig
    downloads: DownloadConfig

    @classmethod
    def from_file(cls, path: str | Path) -> "MobileEmulatorSettings":
        config_path = Path(path).resolve()
        with config_path.open("rb") as stream:
            data = _expand_environment(tomllib.load(stream))

        def section(name: str) -> dict[str, Any]:
            result = data.get(name)
            if not isinstance(result, dict):
                raise ValueError(f"Missing [{name}] section in {config_path}")
            return result

        logging, server = section("logging"), section("server")
        mobile, state, downloads = section("mobile"), section("state"), section("downloads")
        base_url = str(server["base_url"]).strip().rstrip("/")
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("server.base_url must be an absolute http(s) URL")
        device_id = str(mobile["device_id"]).strip()
        if not device_id:
            raise ValueError("mobile.device_id must not be empty")
        file_path_value = str(logging.get("file_path", "")).strip()
        result = cls(
            logging=LoggingConfig(
                level=str(logging.get("level", "INFO")).upper(),
                console=bool(logging.get("console", True)),
                file_path=_path(config_path, file_path_value) if file_path_value else None,
                max_bytes=int(_positive(int(logging.get("max_bytes", 5 * 1024 * 1024)), "logging.max_bytes")),
                backup_count=int(_positive(int(logging.get("backup_count", 3)), "logging.backup_count", zero_allowed=True)),
            ),
            server=ServerConfig(
                base_url=base_url,
                request_timeout_seconds=float(_positive(float(server.get("request_timeout_seconds", 15)), "server.request_timeout_seconds")),
            ),
            mobile=MobileConfig(
                device_id=device_id,
                installation_code=str(mobile.get("installation_code", "")).strip(),
            ),
            state=StateConfig(session_path=_path(config_path, str(state["session_path"]))),
            downloads=DownloadConfig(directory=_path(config_path, str(downloads["directory"]))),
        )
        if not result.logging.console and result.logging.file_path is None:
            raise ValueError("At least one logging destination must be configured")
        return result
