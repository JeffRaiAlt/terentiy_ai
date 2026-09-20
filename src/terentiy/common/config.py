from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_ENV_PATTERN = re.compile(r"\$\{([A-Z][A-Z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    """Рекурсивно раскрыть `${NAME}` и `${NAME:-default}` в значениях TOML."""
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        """Подставить одну переменную либо ее явно заданное значение по умолчанию."""
        name = match.group(1)
        default = match.group(2)
        if name not in os.environ and default is None:
            raise ValueError(f"Environment variable {name} is required")
        return os.environ.get(name, default or "")

    return _ENV_PATTERN.sub(replace, value)


def load_toml(path: str | Path) -> dict[str, Any]:
    """Прочитать TOML-файл целиком и раскрыть ссылки на переменные окружения."""
    with Path(path).open("rb") as file:
        return _expand_env(tomllib.load(file))


def _load_section(path: str | Path, section: str) -> dict[str, Any]:
    """Expand secrets only for the component being started."""
    with Path(path).open("rb") as file:
        data = tomllib.load(file)
    if section not in data:
        raise ValueError(f"Missing [{section}] section in {path}")
    return _expand_env(data[section])


def _resolve_config_path(config_path: Path, value: str | Path) -> Path:
    """Вернуть абсолютный нормализованный путь из значения в TOML-конфигурации."""
    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


@dataclass(frozen=True)
class ServerConfig:
    """Типизированная конфигурация локального backend-сервера."""
    host: str
    port: int
    database_path: Path
    installation_codes_path: Path
    agent_offline_after_seconds: int = 30

    @classmethod
    def from_file(cls, path: str | Path) -> "ServerConfig":
        """Создать настройки сервера из секции ``[server]`` TOML-файла."""
        config_path = Path(path).resolve()
        data = _load_section(path, "server")
        return cls(
            host=data["host"], port=int(data["port"]),
            database_path=_resolve_config_path(config_path, data["database_path"]),
            installation_codes_path=_resolve_config_path(config_path, data["installation_codes_path"]),
            agent_offline_after_seconds=int(data.get("agent_offline_after_seconds", 30)),
        )


@dataclass(frozen=True)
class LoggingConfig:
    """Общие настройки наглядного журнала всех локальных компонентов."""

    level: str = "INFO"
    console: bool = True
    file_path: Path | None = None
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3

    @classmethod
    def from_file(cls, path: str | Path) -> "LoggingConfig":
        """Прочитать необязательную секцию ``[logging]`` с безопасным default."""
        config_path = Path(path).resolve()
        with config_path.open("rb") as file:
            data = tomllib.load(file).get("logging", {})
        file_value = str(data.get("file_path", "")).strip()
        max_bytes = int(data.get("max_bytes", 5 * 1024 * 1024))
        backup_count = int(data.get("backup_count", 3))
        if max_bytes <= 0:
            raise ValueError("logging.max_bytes must be positive")
        if backup_count < 0:
            raise ValueError("logging.backup_count must not be negative")
        return cls(
            level=str(data.get("level", "INFO")).upper(),
            console=bool(data.get("console", True)),
            file_path=_resolve_config_path(config_path, file_value) if file_value else None,
            max_bytes=max_bytes,
            backup_count=backup_count,
        )


@dataclass(frozen=True)
class CameraConfig:
    """Parameters required to open and read the single RTSP camera."""

    rtsp_url: str = ""
    open_timeout_ms: int = 5000
    read_timeout_ms: int = 5000


@dataclass(frozen=True)
class FrameSourceConfig:
    """Выбор реализации источника кадров для edge-агента."""

    type: str = "camera"


@dataclass(frozen=True)
class VideoDirectoryConfig:
    """Настройки конечного источника видеофрагментов."""

    path: Path = Path()


@dataclass(frozen=True)
class MlConfig:
    """Настройки локального YOLO-инференса только для класса person."""

    provider: str = "ultralytics"
    weights: str = "yolo26m.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    image_size: int = 640
    device: str = "auto"
    diagnostic_image_directory: Path = Path("var/ml-diagnostics")


@dataclass(frozen=True)
class MotionConfig:
    """Настройки независимой детекции изменений для неподвижной камеры."""

    sample_interval_seconds: float = 1.0
    processing_width: int = 640
    pixel_threshold: int = 25
    min_area_ratio: float = 0.002
    ignore_top_ratio: float = 0.08
    blur_kernel_size: int = 5
    dilation_iterations: int = 2


@dataclass(frozen=True)
class PoseConfig:
    """Настройки независимого YOLO pose-инференса и его локальной диагностики."""

    # Веса pose-модели намеренно не совпадают с весами person detector.
    weights: str = "yolo26n-pose.pt"
    # Имя backend-а выбирает реализацию контракта, не меняя остальной edge pipeline.
    provider: str = "ultralytics"
    # Порог уверенности передаётся непосредственно в Ultralytics.
    confidence_threshold: float = 0.15
    # Отдельный порог для keypoints: слабые точки не засоряют JPEG и журнал.
    keypoint_confidence_threshold: float = 0.25
    # IoU управляет объединением пересекающихся pose-кандидатов.
    iou_threshold: float = 0.45
    # Размер входа модели; исходный кадр для диагностики не уменьшается.
    image_size: int = 640
    # ``auto`` выбирает ускоритель так же, как и обычная YOLO-модель.
    device: str = "auto"
    # Pose запускается независимо от публикации кадров и motion detection.
    sample_interval_seconds: float = 0.5
    # На бою запись изображений выключена, но координаты остаются в логе.
    diagnostic_enabled: bool = False
    # Каталог pose-JPEG отделён от существующей ML/motion-диагностики.
    diagnostic_image_directory: Path = Path("var/pose-diagnostics")
    # После записи храним только указанное число самых новых изображений.
    diagnostic_max_images: int = 100
    # Узкие вертикальные объекты не считаются человеком, даже если YOLO дал им позу.
    min_keypoint_span_pixels: float = 80.0
    # MediaPipe умеет возвращать несколько поз; для домашней камеры достаточно одной.
    mediapipe_num_poses: int = 1
    # Эти три порога использует сам MediaPipe на этапах detection/presence/tracking.
    mediapipe_min_pose_detection_confidence: float = 0.5
    mediapipe_min_pose_presence_confidence: float = 0.5
    mediapipe_min_tracking_confidence: float = 0.5
    # Связывать pose одного человека между соседними кадрами и присваивать track_id.
    tracking_enabled: bool = False
    # Имя встроенной конфигурации Ultralytics tracker-а либо путь к пользовательскому YAML.
    tracking_tracker: str = "bytetrack.yaml"
    # Ограничивает in-memory историю одного track_id для локального analyzer-а.
    tracking_history_seconds: float = 15.0
    # JSONL без изображений: заготовка для будущей отправки observations на backend.
    tracking_observations_directory: Path = Path("var/pose-observations")
    # ONNX runtime-пайплайн: person detector выдаёт bbox, RTMPose выдаёт keypoints внутри bbox.
    onnx_detector_weights: str = "yolo26m.onnx"
    onnx_pose_weights: str = "models/rtmpose-t/end2end.onnx"
    onnx_person_detector: str = "yolo"


@dataclass(frozen=True)
class AgentConfig:
    """Настройки edge-агента, его идентификаторов и периодических операций."""
    server_url: str
    state_path: Path
    agent_name: str
    camera_id: str
    software_version: str
    installation_code: str
    heartbeat_interval_seconds: float
    image_publish_interval_seconds: float
    registration_poll_seconds: float
    camera: CameraConfig
    ml: MlConfig = field(default_factory=MlConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    frame_source: FrameSourceConfig = field(default_factory=FrameSourceConfig)
    video_directory: VideoDirectoryConfig = field(default_factory=VideoDirectoryConfig)

    @classmethod
    def from_file(cls, path: str | Path) -> "AgentConfig":
        """Создать настройки агента и камеры из секции ``[agent]``."""
        config_path = Path(path).resolve()
        data = _load_section(path, "agent")
        camera = data.get("camera", {})
        frame_source_data = data.get("frame_source", {})
        frame_source_type = str(frame_source_data.get("type", "camera")).strip().lower()
        if frame_source_type not in {"camera", "video_directory"}:
            raise ValueError(
                "agent.frame_source.type must be 'camera' or 'video_directory'"
            )
        video_directory_data = data.get("video_directory", {})
        video_directory_value = str(video_directory_data.get("path", "")).strip()
        if frame_source_type == "video_directory" and not video_directory_value:
            raise ValueError(
                "agent.video_directory.path is required for video_directory source"
            )
        video_directory_path = (
            _resolve_config_path(config_path, video_directory_value)
            if video_directory_value else Path()
        )
        ml = data.get("ml", {})
        motion = data.get("motion", {})
        pose = data["pose"]
        state_path = _resolve_config_path(config_path, data["state_path"])
        diagnostic_image_directory = _resolve_config_path(
            config_path, ml.get("diagnostic_image_directory", "var/ml-diagnostics")
        )
        weights = _resolve_config_path(config_path, ml.get("weights", "yolo26m.pt"))
        pose_diagnostic_image_directory = _resolve_config_path(
            config_path, pose["diagnostic_image_directory"]
        )
        pose_weights = _resolve_config_path(config_path, pose["weights"])
        return cls(
            server_url=data["server_url"].rstrip("/"),
            state_path=state_path, agent_name=data["agent_name"],
            camera_id=data["camera_id"], software_version=data["software_version"], installation_code=data["installation_code"],
            heartbeat_interval_seconds=float(data.get("heartbeat_interval_seconds", 5)),
            image_publish_interval_seconds=float(data.get("image_publish_interval_seconds", 5)),
            registration_poll_seconds=float(data.get("registration_poll_seconds", 2)),
            camera=CameraConfig(
                rtsp_url=camera.get("rtsp_url", ""),
                open_timeout_ms=int(camera.get("open_timeout_ms", 5000)),
                read_timeout_ms=int(camera.get("read_timeout_ms", 5000)),
            ),
            frame_source=FrameSourceConfig(type=frame_source_type),
            video_directory=VideoDirectoryConfig(path=video_directory_path),
            ml=MlConfig(
                provider=str(ml.get("provider", "ultralytics")),
                weights=str(weights),
                confidence_threshold=float(ml.get("confidence_threshold", 0.25)),
                iou_threshold=float(ml.get("iou_threshold", 0.45)),
                image_size=int(ml.get("image_size", 640)),
                device=str(ml.get("device", "auto")),
                diagnostic_image_directory=diagnostic_image_directory,
            ),
            motion=MotionConfig(
                sample_interval_seconds=float(motion.get("sample_interval_seconds", 1.0)),
                processing_width=int(motion.get("processing_width", 640)),
                pixel_threshold=int(motion.get("pixel_threshold", 25)),
                min_area_ratio=float(motion.get("min_area_ratio", 0.002)),
                ignore_top_ratio=float(motion.get("ignore_top_ratio", 0.08)),
                blur_kernel_size=int(motion.get("blur_kernel_size", 5)),
                dilation_iterations=int(motion.get("dilation_iterations", 2)),
            ),
            pose=PoseConfig(
                weights=str(pose_weights),
                provider=str(pose["provider"]),
                confidence_threshold=float(pose["confidence_threshold"]),
                keypoint_confidence_threshold=float(pose["keypoint_confidence_threshold"]),
                iou_threshold=float(pose["iou_threshold"]),
                image_size=int(pose["image_size"]),
                device=str(pose["device"]),
                sample_interval_seconds=float(pose["sample_interval_seconds"]),
                diagnostic_enabled=bool(pose["diagnostic_enabled"]),
                diagnostic_image_directory=pose_diagnostic_image_directory,
                diagnostic_max_images=int(pose["diagnostic_max_images"]),
                min_keypoint_span_pixels=float(pose["min_keypoint_span_pixels"]),
                mediapipe_num_poses=int(pose["mediapipe_num_poses"]),
                mediapipe_min_pose_detection_confidence=float(
                    pose["mediapipe_min_pose_detection_confidence"]
                ),
                mediapipe_min_pose_presence_confidence=float(
                    pose["mediapipe_min_pose_presence_confidence"]
                ),
                mediapipe_min_tracking_confidence=float(pose["mediapipe_min_tracking_confidence"]),
                tracking_enabled=bool(pose.get("tracking_enabled", False)),
                tracking_tracker=str(pose.get("tracking_tracker", "bytetrack.yaml")),
                tracking_history_seconds=float(pose.get("tracking_history_seconds", 15.0)),
                tracking_observations_directory=_resolve_config_path(
                    config_path, pose.get("tracking_observations_directory", "var/pose-observations")
                ),
                onnx_detector_weights=str(_resolve_config_path(config_path, pose.get("onnx_detector_weights", "yolo26m.onnx"))),
                onnx_pose_weights=str(_resolve_config_path(config_path, pose.get("onnx_pose_weights", "models/rtmpose-t/end2end.onnx"))),
                onnx_person_detector=str(pose.get("onnx_person_detector", "yolo")),
            ),
        )


@dataclass(frozen=True)
class MobileConfig:
    """Настройки подключения CLI-эмулятора к backend."""
    server_url: str
    image_directory: Path
    log_path: Path
    device_id: str

    @classmethod
    def from_file(cls, path: str | Path) -> "MobileConfig":
        """Создать настройки эмулятора из секции ``[mobile]``."""
        config_path = Path(path).resolve()
        data = _load_section(path, "mobile")
        return cls(
            server_url=data["server_url"].rstrip("/"),
            image_directory=_resolve_config_path(
                config_path, data.get("image_directory", "var/mobile-images")
            ),
            log_path=_resolve_config_path(config_path, data.get("log_path", "var/logs/mobile.log")),
            device_id=data["device_id"],
        )
