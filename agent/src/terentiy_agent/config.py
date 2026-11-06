"""Typed, self-contained configuration for the edge agent."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv


_ENVIRONMENT_VALUE = re.compile(
    r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}"
)


def _expand_environment(value: Any) -> Any:
    """Expand ``${NAME}`` and ``${NAME:-default}`` recursively in TOML data."""
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        default = match.group("default")
        value_from_environment = os.environ.get(name)
        if value_from_environment is not None:
            return value_from_environment
        if default is not None:
            return default
        raise ValueError(f"Missing required environment variable: {name}")

    return _ENVIRONMENT_VALUE.sub(replace, value)


def _resolve_path(config_path: Path, value: str | Path) -> Path:
    """Resolve a configuration path relative to the TOML file."""
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def _load_local_environment(config_path: Path) -> None:
    """Load local dotenv files without overriding IDE/Docker environment.

    ``.env.local`` is the canonical format, matching the server.  The legacy
    ``.env`` remains a fallback so existing local agent installations continue
    to start while they are migrated.
    """
    project_path = config_path.parent.parent
    load_dotenv(project_path / ".env.local", override=False)
    load_dotenv(project_path / ".env", override=False)


def _positive(value: float | int, name: str, *, allow_zero: bool = False) -> float | int:
    if value < 0 or (value == 0 and not allow_zero):
        comparator = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {comparator}")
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
class AgentIdentityConfig:
    name: str
    camera_id: str
    software_version: str
    installation_code: str
    loop_idle_seconds: float
    registration_retry_seconds: float


@dataclass(frozen=True)
class StateConfig:
    identity_path: Path
    pending_commands_path: Path


@dataclass(frozen=True)
class HealthConfig:
    heartbeat_interval_seconds: float
    stream_stale_after_seconds: float


@dataclass(frozen=True)
class CameraConfig:
    source: str
    rtsp_url: str
    open_timeout_ms: int
    read_timeout_ms: int
    reconnect_delay_seconds: float


@dataclass(frozen=True)
class VirtualCameraConfig:
    """Settings for a local directory of video fragments."""
    directory: Path
    loop: bool
    archive_directory: Path | None
    watch_interval_seconds: float


@dataclass(frozen=True)
class FrameConfig:
    upload_interval_seconds: float
    jpeg_quality: int
    max_width: int
    max_height: int
    spool_directory: Path
    max_spool_size_mb: int
    max_pending_frames: int
    upload_batch_size: int


@dataclass(frozen=True)
class VideoBufferConfig:
    enabled: bool
    directory: Path
    clips_directory: Path
    segment_duration_seconds: float
    retention_seconds: float
    max_size_mb: int
    fps: float
    codec: str
    maximum_frame_gap_seconds: float = 0.3


@dataclass(frozen=True)
class CommandConfig:
    poll_interval_seconds: float
    poll_limit: int
    retry_interval_seconds: float


@dataclass(frozen=True)
class AgentSettings:
    logging: LoggingConfig
    server: ServerConfig
    agent: AgentIdentityConfig
    state: StateConfig
    health: HealthConfig
    camera: CameraConfig
    virtual_camera: VirtualCameraConfig
    frames: FrameConfig
    video_buffer: VideoBufferConfig
    commands: CommandConfig

    @classmethod
    def from_file(cls, path: str | Path) -> "AgentSettings":
        """Read local environment, then parse and validate the complete configuration."""
        config_path = Path(path).resolve()
        _load_local_environment(config_path)
        with config_path.open("rb") as file:
            raw = _expand_environment(tomllib.load(file))

        def section(name: str) -> dict[str, Any]:
            value = raw.get(name)
            if not isinstance(value, dict):
                raise ValueError(f"Missing [{name}] section in {config_path}")
            return value

        logging = section("logging")
        server = section("server")
        agent = section("agent")
        state = section("state")
        health = section("health")
        camera = section("camera")
        virtual_camera = raw.get("virtual_camera", {})
        if not isinstance(virtual_camera, dict):
            raise ValueError("[virtual_camera] must be a TOML table")
        frames = section("frames")
        video_buffer = section("video_buffer")
        commands = section("commands")

        base_url = str(server["base_url"]).rstrip("/")
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("server.base_url must be an absolute http(s) URL")
        camera_source = str(camera.get("source", "rtsp")).strip().lower()
        if camera_source not in {"rtsp", "virtual"}:
            raise ValueError("camera.source must be 'rtsp' or 'virtual'")
        if camera_source == "rtsp" and not str(camera.get("rtsp_url", "")).strip():
            raise ValueError("camera.rtsp_url is required when camera.source is 'rtsp'")
        if camera_source == "virtual" and not str(virtual_camera.get("directory", "")).strip():
            raise ValueError("virtual_camera.directory is required when camera.source is 'virtual'")

        jpeg_quality = int(frames.get("jpeg_quality", 85))
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("frames.jpeg_quality must be between 1 and 100")
        codec = str(video_buffer.get("codec", "mp4v"))
        if len(codec) != 4:
            raise ValueError("video_buffer.codec must contain exactly four characters")

        file_path_value = str(logging.get("file_path", "")).strip()
        max_bytes = int(logging.get("max_bytes", 5 * 1024 * 1024))
        backup_count = int(logging.get("backup_count", 3))
        _positive(max_bytes, "logging.max_bytes")
        _positive(backup_count, "logging.backup_count", allow_zero=True)

        settings = cls(
            logging=LoggingConfig(
                level=str(logging.get("level", "INFO")).upper(),
                console=bool(logging.get("console", True)),
                file_path=(
                    _resolve_path(config_path, file_path_value) if file_path_value else None
                ),
                max_bytes=max_bytes,
                backup_count=backup_count,
            ),
            server=ServerConfig(
                base_url=base_url,
                request_timeout_seconds=float(_positive(
                    float(server.get("request_timeout_seconds", 15)),
                    "server.request_timeout_seconds",
                )),
            ),
            agent=AgentIdentityConfig(
                name=str(agent["name"]),
                camera_id=str(agent["camera_id"]),
                software_version=str(agent["software_version"]),
                installation_code=str(agent["installation_code"]),
                loop_idle_seconds=float(_positive(
                    float(agent.get("loop_idle_seconds", 0.05)),
                    "agent.loop_idle_seconds",
                    allow_zero=True,
                )),
                registration_retry_seconds=float(_positive(
                    float(agent.get("registration_retry_seconds", 5)),
                    "agent.registration_retry_seconds",
                )),
            ),
            state=StateConfig(
                identity_path=_resolve_path(config_path, str(state["identity_path"])),
                pending_commands_path=_resolve_path(
                    config_path, str(state["pending_commands_path"])
                ),
            ),
            health=HealthConfig(
                heartbeat_interval_seconds=float(_positive(
                    float(health.get("heartbeat_interval_seconds", 10)),
                    "health.heartbeat_interval_seconds",
                )),
                stream_stale_after_seconds=float(_positive(
                    float(health.get("stream_stale_after_seconds", 10)),
                    "health.stream_stale_after_seconds",
                )),
            ),
            camera=CameraConfig(
                source=camera_source,
                rtsp_url=str(camera["rtsp_url"]),
                open_timeout_ms=int(_positive(
                    int(camera.get("open_timeout_ms", 5000)), "camera.open_timeout_ms"
                )),
                read_timeout_ms=int(_positive(
                    int(camera.get("read_timeout_ms", 5000)), "camera.read_timeout_ms"
                )),
                reconnect_delay_seconds=float(_positive(
                    float(camera.get("reconnect_delay_seconds", 5)),
                    "camera.reconnect_delay_seconds",
                )),
            ),
            virtual_camera=VirtualCameraConfig(
                directory=_resolve_path(config_path, str(virtual_camera.get("directory", "../var/video-fragments"))),
                loop=bool(virtual_camera.get("loop", True)),
                archive_directory=(
                    _resolve_path(config_path, str(virtual_camera["archive_directory"]))
                    if str(virtual_camera.get("archive_directory", "")).strip()
                    else None
                ),
                watch_interval_seconds=float(_positive(
                    float(virtual_camera.get("watch_interval_seconds", 1)),
                    "virtual_camera.watch_interval_seconds",
                )),
            ),
            frames=FrameConfig(
                upload_interval_seconds=float(_positive(
                    float(frames.get("upload_interval_seconds", 1)),
                    "frames.upload_interval_seconds",
                )),
                jpeg_quality=jpeg_quality,
                max_width=int(_positive(int(frames.get("max_width", 1280)), "frames.max_width")),
                max_height=int(_positive(int(frames.get("max_height", 720)), "frames.max_height")),
                spool_directory=_resolve_path(config_path, str(frames["spool_directory"])),
                max_spool_size_mb=int(_positive(
                    int(frames.get("max_spool_size_mb", 1024)), "frames.max_spool_size_mb"
                )),
                max_pending_frames=int(_positive(
                    int(frames.get("max_pending_frames", 100)), "frames.max_pending_frames"
                )),
                upload_batch_size=int(_positive(
                    int(frames.get("upload_batch_size", 3)), "frames.upload_batch_size"
                )),
            ),
            video_buffer=VideoBufferConfig(
                enabled=bool(video_buffer.get("enabled", True)),
                directory=_resolve_path(config_path, str(video_buffer["directory"])),
                clips_directory=_resolve_path(
                    config_path, str(video_buffer["clips_directory"])
                ),
                segment_duration_seconds=float(_positive(
                    float(video_buffer.get("segment_duration_seconds", 2)),
                    "video_buffer.segment_duration_seconds",
                )),
                retention_seconds=float(_positive(
                    float(video_buffer.get("retention_seconds", 60)),
                    "video_buffer.retention_seconds",
                )),
                max_size_mb=int(_positive(
                    int(video_buffer.get("max_size_mb", 2048)),
                    "video_buffer.max_size_mb",
                )),
                fps=float(_positive(
                    float(video_buffer.get("fps", 15)), "video_buffer.fps"
                )),
                codec=codec,
                maximum_frame_gap_seconds=float(_positive(
                    float(video_buffer.get("maximum_frame_gap_seconds", 0.3)),
                    "video_buffer.maximum_frame_gap_seconds",
                )),
            ),
            commands=CommandConfig(
                poll_interval_seconds=float(_positive(
                    float(commands.get("poll_interval_seconds", 3)),
                    "commands.poll_interval_seconds",
                )),
                poll_limit=int(_positive(
                    int(commands.get("poll_limit", 20)), "commands.poll_limit"
                )),
                retry_interval_seconds=float(_positive(
                    float(commands.get("retry_interval_seconds", 5)),
                    "commands.retry_interval_seconds",
                )),
            ),
        )
        if not settings.logging.console and settings.logging.file_path is None:
            raise ValueError("At least one logging destination must be configured")
        if not settings.agent.name.strip() or not settings.agent.camera_id.strip():
            raise ValueError("agent.name and agent.camera_id must not be empty")
        if settings.camera.source == "rtsp" and not settings.camera.rtsp_url.strip():
            raise ValueError("camera.rtsp_url must not be empty")
        return settings
