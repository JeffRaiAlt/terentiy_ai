"""Фабрика pose backend-ов: только здесь конфигурация связывается с реализациями ML."""

from __future__ import annotations

from terentiy.common.config import PoseConfig
from terentiy.ml.model import (
    MediaPipePoseLandmarkerModel,
    OnnxRtmPoseDetectionModel,
    PoseDetectionModel,
    UltralyticsYoloPoseDetectionModel,
)


class PoseModelFactory:
    """Создаёт одну реализацию ``PoseDetectionModel`` по имени provider из TOML."""

    @staticmethod
    def create(config: PoseConfig) -> PoseDetectionModel:
        """Вернуть настроенную модель, не раскрывая выбор backend-а edge-агенту."""
        # Нормализация позволяет безопасно писать имя backend-а в TOML в любом регистре.
        provider = config.provider.strip().lower()
        if provider == "ultralytics":
            return UltralyticsYoloPoseDetectionModel(
                weights=config.weights,
                confidence_threshold=config.confidence_threshold,
                iou_threshold=config.iou_threshold,
                image_size=config.image_size,
                device=config.device,
                # ID приходит от общего person tracker-а; pose-модель не ведёт свой ByteTrack.
                tracking_enabled=False,
                tracking_tracker=config.tracking_tracker,
            )
        if provider == "mediapipe":
            return MediaPipePoseLandmarkerModel(
                # В этом backend-е ``weights`` хранит путь к MediaPipe ``.task`` bundle.
                model_path=config.weights,
                num_poses=config.mediapipe_num_poses,
                min_pose_detection_confidence=config.mediapipe_min_pose_detection_confidence,
                min_pose_presence_confidence=config.mediapipe_min_pose_presence_confidence,
                min_tracking_confidence=config.mediapipe_min_tracking_confidence,
            )
        if provider == "onnx_rtmpose":
            return OnnxRtmPoseDetectionModel(
                detector_path=config.onnx_detector_weights, pose_path=config.onnx_pose_weights, detector_type=config.onnx_person_detector,
                confidence_threshold=config.confidence_threshold,
                image_size=config.image_size,
            )
        # Ошибка startup лучше молчаливого запуска не того backend-а.
        raise ValueError(
            f"Unsupported pose provider {config.provider!r}; use 'ultralytics', 'mediapipe' or 'onnx_rtmpose'"
        )
