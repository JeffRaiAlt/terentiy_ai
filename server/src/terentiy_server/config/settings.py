"""Самодостаточная типизированная конфигурация server-процессов.

Один TOML читается API, worker и migration CLI. Здесь выполняется только
разбор/валидация: бизнес-код получает неизменяемые dataclass, а не произвольный
словарь с неявными default-ами.
"""

from __future__ import annotations

import os
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from terentiy_server.domain.types import OnnxPersonDetector, PersonProvider, PoseProvider


_ENV_VALUE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")


def _expand_environment(value: Any) -> Any:
    """Рекурсивно раскрыть ``${NAME}`` и ``${NAME:-default}`` в TOML-значениях.

    Подстановка выполняется до приведения типов, поэтому URL БД и пути одинаково
    работают в Docker, PowerShell и IDE. Отсутствующая обязательная переменная
    останавливает старт процесса раньше, чем будет создано подключение к БД.
    """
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
    """Разрешить относительный путь от каталога TOML, а не от текущего cwd."""
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (config_path.parent / candidate).resolve()


def _load_local_environment(config_path: Path) -> None:
    """Подгрузить локальный ``.env.local``, не перекрывая Docker/IDE environment."""
    load_dotenv(config_path.parent.parent / ".env.local", override=False)


def _positive(value: float | int, name: str, *, zero_allowed: bool = False) -> float | int:
    """Проверить общий инвариант числового параметра и дать имя TOML-поля в ошибке."""
    if value < 0 or (value == 0 and not zero_allowed):
        qualifier = "non-negative" if zero_allowed else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return value


@dataclass(frozen=True)
class LoggingConfig:
    """Куда и в каком объёме пишет operational logger процесса."""
    level: str
    console: bool
    server_file_path: Path | None
    worker_file_path: Path | None
    max_bytes: int
    backup_count: int

    def file_path_for(self, process_name: str) -> Path | None:
        if process_name == "SERVER":
            return self.server_file_path
        if process_name == "WORKER":
            return self.worker_file_path
        raise ValueError(f"Unsupported logging process: {process_name}")


@dataclass(frozen=True)
class DiagnosticsConfig:
    """JSONL и необязательные визуальные артефакты ML-диагностики."""
    ml_jsonl_directory: Path
    debug_images_enabled: bool
    debug_images_directory: Path


@dataclass(frozen=True)
class HttpConfig:
    """Сетевой bind API и защитные лимиты входящих media."""
    host: str
    port: int
    max_frame_size_mb: int
    max_clip_size_mb: int
    agent_offline_after_seconds: float


@dataclass(frozen=True)
class DatabaseConfig:
    """URL PostgreSQL и границы SQLAlchemy connection pool."""
    url: str
    pool_size: int
    max_overflow: int
    lock_timeout_seconds: float = 2
    statement_timeout_seconds: float = 10
    connect_timeout_seconds: int = 5

    def __post_init__(self) -> None:
        for value in (self.lock_timeout_seconds, self.statement_timeout_seconds, self.connect_timeout_seconds):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("database timeouts must be positive and finite")
        if type(self.connect_timeout_seconds) is not int:
            raise ValueError("database.connect_timeout_seconds must be an integer")


@dataclass(frozen=True)
class StorageConfig:
    """Корень immutable JPEG/MP4 storage."""
    root_directory: Path


@dataclass(frozen=True)
class SecurityConfig:
    """Секрет pepper, участвующий в HMAC bearer token."""
    token_pepper: str


@dataclass(frozen=True)
class InstallationCodeConfig:
    """Путь к локальному, не хранимому в БД реестру кодов установки."""
    path: Path


@dataclass(frozen=True)
class WorkerConfig:
    """Параметры polling, retry и времени жизни claim/lease ML worker."""
    poll_interval_seconds: float
    max_attempts: int
    stale_job_after_seconds: float


@dataclass(frozen=True)
class PersonModelConfig:
    """Параметры person provider: реализация, веса и пороги bbox."""
    provider: PersonProvider
    weights: Path
    confidence_threshold: float
    iou_threshold: float
    image_size: int


@dataclass(frozen=True)
class PoseModelConfig:
    """Параметры pose provider и его provider-specific входов.

    Поля MediaPipe/ONNX существуют в общем контракте, но использует их только
    выбранный adapter; переключение provider не меняет остальной ML pipeline.
    """
    provider: PoseProvider
    weights: Path
    confidence_threshold: float
    keypoint_confidence_threshold: float
    iou_threshold: float
    image_size: int
    mediapipe_num_poses: int
    mediapipe_min_pose_detection_confidence: float
    mediapipe_min_pose_presence_confidence: float
    mediapipe_min_tracking_confidence: float
    onnx_detector_weights: Path
    onnx_person_detector: OnnxPersonDetector
    top_down_crop_margin_ratio: float


@dataclass(frozen=True)
class MlConfig:
    """Общие настройки inference, tracking и правил падения worker-процесса."""
    device: str
    person: PersonModelConfig
    pose: PoseModelConfig
    rules_path: Path
    tracking_history_seconds: float
    tracking_max_consecutive_pose_misses: int
    tracking_iou_threshold: float
    fall_cooldown_seconds: float
    tracking_recovery_max_gap_seconds: float = 1.0
    tracking_recovery_max_center_distance: float = 0.75
    tracking_recovery_max_keypoint_distance: float = 0.75
    tracking_recovery_max_scale_ratio: float = 3.0
    tracking_recovery_ambiguity_margin: float = 0.15


@dataclass(frozen=True)
class ClipCommandConfig:
    """Длина окна видео до и после подтверждённого кадра падения."""
    before_seconds: float
    after_seconds: float


@dataclass(frozen=True)
class ZoneBindingConfig:
    """Небольшой фиксированный набор серверных порогов первого этапа зон."""
    max_zones_per_camera: int
    required_observations: int
    session_timeout_seconds: float
    evaluator_version: str
    recommended_stand_seconds: int = 10


@dataclass(frozen=True)
class MonitoringConfig:
    detection_loss_timeout_seconds: int = 20
    zone_boundary_margin_percent: float = 3.0
    observation_timeout_seconds: float = 30.0
    zone_exit_confirmation_frames: int = 2
    zone_alert_cooldown_seconds: int = 60
    zone_view_search_radius_percent: float = 15.0
    zone_view_confirmation_frames: int = 3
    zone_view_unavailable_timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        if type(self.detection_loss_timeout_seconds) is not int or self.detection_loss_timeout_seconds <= 0:
            raise ValueError("monitoring.detection_loss_timeout_seconds must be a positive integer")
        if type(self.zone_boundary_margin_percent) not in (int, float) or not 0 <= self.zone_boundary_margin_percent <= 100:
            raise ValueError("monitoring.zone_boundary_margin_percent must be between 0 and 100")
        if type(self.observation_timeout_seconds) not in (int, float) or not math.isfinite(self.observation_timeout_seconds) or self.observation_timeout_seconds <= 0:
            raise ValueError("monitoring.observation_timeout_seconds must be positive and finite")

        if type(self.zone_exit_confirmation_frames) is not int or self.zone_exit_confirmation_frames <= 0:
            raise ValueError("monitoring.zone_exit_confirmation_frames must be a positive integer")
        if type(self.zone_alert_cooldown_seconds) is not int or self.zone_alert_cooldown_seconds < 0:
            raise ValueError("monitoring.zone_alert_cooldown_seconds must be a non-negative integer")
        if type(self.zone_view_search_radius_percent) not in (int, float) or not 0 < self.zone_view_search_radius_percent <= 25:
            raise ValueError("monitoring.zone_view_search_radius_percent must be greater than 0 and at most 25")
        if type(self.zone_view_confirmation_frames) is not int or self.zone_view_confirmation_frames < 2:
            raise ValueError("monitoring.zone_view_confirmation_frames must be at least 2")
        timeout = self.zone_view_unavailable_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("monitoring.zone_view_unavailable_timeout_seconds must be positive and finite")



@dataclass(frozen=True)
class FrameCleanupConfig:
    retention_seconds: float = 60
    interval_seconds: float = 5
    batch_size: int = 200

    def __post_init__(self) -> None:
        for value in (self.retention_seconds, self.interval_seconds):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("frame_cleanup timeouts must be positive and finite")
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("frame_cleanup.batch_size must be a positive integer")


@dataclass(frozen=True)
class ServerSettings:
    """Полная неизменяемая конфигурация одного запуска server-процесса."""
    logging: LoggingConfig
    diagnostics: DiagnosticsConfig
    http: HttpConfig
    database: DatabaseConfig
    storage: StorageConfig
    security: SecurityConfig
    installation_codes: InstallationCodeConfig
    worker: WorkerConfig
    ml: MlConfig
    clips: ClipCommandConfig
    zones: ZoneBindingConfig
    monitoring: MonitoringConfig = MonitoringConfig()
    frame_cleanup: FrameCleanupConfig = FrameCleanupConfig()

    @classmethod
    def from_file(cls, path: str | Path) -> ServerSettings:
        """Прочитать TOML, environment и вернуть валидированный типизированный снимок.

        Порядок важен: сначала загружается ``.env.local`` без override, затем
        TOML раскрывает ссылки на environment, далее пути разрешаются от TOML и
        только затем проверяются числовые диапазоны. В итоге API/worker либо
        стартуют с полностью согласованными параметрами, либо не стартуют вовсе.
        """
        config_path = Path(path).resolve()
        _load_local_environment(config_path)
        with config_path.open("rb") as stream:
            data = _expand_environment(tomllib.load(stream))

        def section(name: str) -> dict[str, Any]:
            candidate = data.get(name)
            if not isinstance(candidate, dict):
                raise ValueError(f"Missing [{name}] section in {config_path}")
            return candidate

        # ``[diagnostics]`` имеет default ради обратной совместимости существующих
        # локальных server.toml; остальные секции обязательны для безопасного старта.
        logging = section("logging")
        diagnostics = data.get("diagnostics", {})
        if not isinstance(diagnostics, dict):
            raise ValueError(f"[diagnostics] must be a table in {config_path}")
        server = section("server")
        database = section("database")
        storage = section("storage")
        security = section("security")
        installation_codes = section("installation_codes")
        worker = section("worker")
        ml = section("ml")
        person = ml.get("person", {})
        pose = ml.get("pose", {})
        clips = section("clips")
        zones = data.get("zones", {})
        if not isinstance(zones, dict):
            raise ValueError("[zones] must be a table in server configuration")

        stand_seconds = zones.get("recommended_stand_seconds", ZoneBindingConfig.recommended_stand_seconds)
        if type(stand_seconds) is not int or stand_seconds <= 0:
            raise ValueError("zones.recommended_stand_seconds must be a positive integer")

        level = str(logging.get("level", "INFO")).upper()
        # ``file_path`` was the original shared destination.  Retain it for
        # existing local configs, but derive a sibling worker log so the two
        # independent processes no longer mix their operational records.
        legacy_file_value = str(logging.get("file_path", "")).strip()
        server_file_value = str(logging.get("server_file_path", legacy_file_value)).strip()
        worker_file_value = str(logging.get("worker_file_path", "")).strip()
        if not worker_file_value and legacy_file_value:
            legacy_path = Path(legacy_file_value)
            worker_file_value = str(legacy_path.with_name("worker.log"))
        logging_config = LoggingConfig(
            level=level,
            console=bool(logging.get("console", True)),
            server_file_path=_path(config_path, server_file_value) if server_file_value else None,
            worker_file_path=_path(config_path, worker_file_value) if worker_file_value else None,
            max_bytes=int(_positive(int(logging.get("max_bytes", 10 * 1024 * 1024)), "logging.max_bytes")),
            backup_count=int(_positive(int(logging.get("backup_count", 5)), "logging.backup_count", zero_allowed=True)),
        )
        if not logging_config.console and not (
            logging_config.server_file_path or logging_config.worker_file_path
        ):
            raise ValueError("At least one logging destination must be configured")
        port = int(_positive(int(server.get("port", 8080)), "server.port"))
        if port > 65535:
            raise ValueError("server.port must not exceed 65535")
        database_url = str(database["url"])
        if not database_url.startswith("postgresql+"):
            raise ValueError("database.url must use a SQLAlchemy PostgreSQL URL")
        # В этом блоке внешние TOML-строки превращаются в доменные enum, пути и
        # числа. После него сервисы не обязаны повторно валидировать конфигурацию.
        settings = cls(
            logging=logging_config,
            diagnostics=DiagnosticsConfig(
                ml_jsonl_directory=_path(config_path, str(diagnostics.get("ml_jsonl_directory", "../var/ml-diagnostics"))),
                debug_images_enabled=bool(diagnostics.get("debug_images_enabled", False)),
                debug_images_directory=_path(
                    config_path,
                    str(diagnostics.get("debug_images_directory", "../var/ml-debug-images")),
                ),
            ),
            http=HttpConfig(
                host=str(server.get("host", "0.0.0.0")),
                port=port,
                max_frame_size_mb=int(_positive(int(server.get("max_frame_size_mb", 8)), "server.max_frame_size_mb")),
                max_clip_size_mb=int(_positive(int(server.get("max_clip_size_mb", 128)), "server.max_clip_size_mb")),
                agent_offline_after_seconds=float(_positive(float(server.get("agent_offline_after_seconds", 30)), "server.agent_offline_after_seconds")),
            ),
            database=DatabaseConfig(
                url=database_url,
                pool_size=int(_positive(int(database.get("pool_size", 5)), "database.pool_size")),
                max_overflow=int(_positive(int(database.get("max_overflow", 10)), "database.max_overflow", zero_allowed=True)),
                lock_timeout_seconds=database.get("lock_timeout_seconds", 2),
                statement_timeout_seconds=database.get("statement_timeout_seconds", 10),
                connect_timeout_seconds=database.get("connect_timeout_seconds", 5),
            ),
            storage=StorageConfig(root_directory=_path(config_path, str(storage["root_directory"]))),
            security=SecurityConfig(token_pepper=str(security["token_pepper"])),
            installation_codes=InstallationCodeConfig(
                path=_path(config_path, str(installation_codes["path"]))
            ),
            worker=WorkerConfig(
                poll_interval_seconds=float(_positive(float(worker.get("poll_interval_seconds", 1)), "worker.poll_interval_seconds")),
                max_attempts=int(_positive(int(worker.get("max_attempts", 3)), "worker.max_attempts")),
                stale_job_after_seconds=float(_positive(float(worker.get("stale_job_after_seconds", 300)), "worker.stale_job_after_seconds")),
            ),
            ml=MlConfig(
                device=str(ml.get("device", "cpu")),
                person=PersonModelConfig(
                    provider=PersonProvider(str(person.get("provider", PersonProvider.ULTRALYTICS)).strip().lower()),
                    weights=_path(config_path, str(person.get("weights", "../models/person.pt"))),
                    confidence_threshold=float(person.get("confidence_threshold", 0.25)),
                    iou_threshold=float(person.get("iou_threshold", 0.45)),
                    image_size=int(_positive(int(person.get("image_size", 640)), "ml.person.image_size")),
                ),
                pose=PoseModelConfig(
                    provider=PoseProvider(str(pose.get("provider", PoseProvider.ULTRALYTICS)).strip().lower()),
                    weights=_path(config_path, str(pose.get("weights", "../models/pose.pt"))),
                    confidence_threshold=float(pose.get("confidence_threshold", 0.2)),
                    keypoint_confidence_threshold=float(pose.get("keypoint_confidence_threshold", 0.25)),
                    iou_threshold=float(pose.get("iou_threshold", 0.45)),
                    image_size=int(_positive(int(pose.get("image_size", 640)), "ml.pose.image_size")),
                    mediapipe_num_poses=int(_positive(int(pose.get("mediapipe_num_poses", 1)), "ml.pose.mediapipe_num_poses")),
                    mediapipe_min_pose_detection_confidence=float(pose.get("mediapipe_min_pose_detection_confidence", 0.5)),
                    mediapipe_min_pose_presence_confidence=float(pose.get("mediapipe_min_pose_presence_confidence", 0.5)),
                    mediapipe_min_tracking_confidence=float(pose.get("mediapipe_min_tracking_confidence", 0.5)),
                    onnx_detector_weights=_path(config_path, str(pose.get("onnx_detector_weights", "../models/person.onnx"))),
                    onnx_person_detector=OnnxPersonDetector(str(pose.get("onnx_person_detector", OnnxPersonDetector.YOLO)).strip().lower()),
                    top_down_crop_margin_ratio=float(pose.get("top_down_crop_margin_ratio", 0.2)),
                ),
                rules_path=_path(config_path, str(ml["rules_path"])),
                tracking_history_seconds=float(_positive(float(ml.get("tracking_history_seconds", 15)), "ml.tracking_history_seconds")),
                tracking_max_consecutive_pose_misses=int(_positive(int(ml.get("tracking_max_consecutive_pose_misses", 4)), "ml.tracking_max_consecutive_pose_misses")),
                tracking_iou_threshold=float(ml.get("tracking_iou_threshold", 0.2)),
                **{
                    f"tracking_recovery_{name}": float(_positive(
                        float(ml.get(f"tracking_recovery_{name}", default)), f"ml.tracking_recovery_{name}",
                    ))
                    for name, default in (
                        ("max_gap_seconds", 1.0), ("max_center_distance", 0.75),
                        ("max_keypoint_distance", 0.75), ("max_scale_ratio", 3.0),
                        ("ambiguity_margin", 0.15),
                    )
                },
                fall_cooldown_seconds=float(_positive(float(ml.get("fall_cooldown_seconds", 30)), "ml.fall_cooldown_seconds", zero_allowed=True)),
            ),
            clips=ClipCommandConfig(
                before_seconds=float(_positive(float(clips.get("before_seconds", 15)), "clips.before_seconds", zero_allowed=True)),
                after_seconds=float(_positive(float(clips.get("after_seconds", 15)), "clips.after_seconds", zero_allowed=True)),
            ),
            monitoring=MonitoringConfig(**data.get("monitoring", {})),
            frame_cleanup=FrameCleanupConfig(**data.get("frame_cleanup", {})),
            zones=ZoneBindingConfig(
                max_zones_per_camera=int(_positive(int(zones.get("max_zones_per_camera", 10)), "zones.max_zones_per_camera")),
                required_observations=int(_positive(int(zones.get("required_observations", 6)), "zones.required_observations")),
                session_timeout_seconds=float(_positive(float(zones.get("session_timeout_seconds", 60)), "zones.session_timeout_seconds")),
                evaluator_version=str(zones.get("evaluator_version", "zone-evaluator-v1")).strip(),
                recommended_stand_seconds=stand_seconds,
            ),
        )
        # Проверки диапазонов оставлены после сборки: сообщения об ошибке называют
        # исходное поле, а не промежуточную переменную конструктора dataclass.
        if not settings.security.token_pepper:
            raise ValueError("security.token_pepper must not be empty")
        if settings.frame_cleanup.retention_seconds < settings.http.agent_offline_after_seconds:
            raise ValueError("frame_cleanup.retention_seconds must cover server.agent_offline_after_seconds")
        if not settings.zones.evaluator_version:
            raise ValueError("zones.evaluator_version must not be empty")
        if not 0 <= settings.ml.person.confidence_threshold <= 1:
            raise ValueError("ml.person.confidence_threshold must be between 0 and 1")
        if not 0 <= settings.ml.pose.confidence_threshold <= 1:
            raise ValueError("ml.pose.confidence_threshold must be between 0 and 1")
        if not 0 <= settings.ml.pose.keypoint_confidence_threshold <= 1:
            raise ValueError("ml.pose.keypoint_confidence_threshold must be between 0 and 1")
        if settings.ml.pose.top_down_crop_margin_ratio < 0:
            raise ValueError("ml.pose.top_down_crop_margin_ratio must be non-negative")
        for value, name in ((settings.ml.pose.iou_threshold, "ml.pose.iou_threshold"), (settings.ml.pose.mediapipe_min_pose_detection_confidence, "ml.pose.mediapipe_min_pose_detection_confidence"), (settings.ml.pose.mediapipe_min_pose_presence_confidence, "ml.pose.mediapipe_min_pose_presence_confidence"), (settings.ml.pose.mediapipe_min_tracking_confidence, "ml.pose.mediapipe_min_tracking_confidence")):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 <= settings.ml.tracking_iou_threshold <= 1:
            raise ValueError("ml.tracking_iou_threshold must be between 0 and 1")
        return settings


def config_path_from_environment() -> Path:
    """Вернуть общий путь TOML для console scripts; environment имеет приоритет."""
    return Path(os.environ.get("TERENTIY_SERVER_CONFIG", "config/server.toml"))
