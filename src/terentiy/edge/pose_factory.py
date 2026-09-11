"""Фабрика pose backend-ов: только здесь конфигурация связывается с реализациями ML."""

from __future__ import annotations

from terentiy.common.config import PoseConfig
from terentiy.ml.model import (
    MediaPipePoseLandmarkerModel,
    OnnxRtmPoseDetectionModel,
    MMPoseModel,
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
                keypoint_confidence_threshold=config.keypoint_confidence_threshold,
                iou_threshold=config.iou_threshold,
                image_size=config.image_size,
                device=config.device,
                min_keypoint_span_pixels=config.min_keypoint_span_pixels,
            )
        if provider == "mediapipe":
            return MediaPipePoseLandmarkerModel(
                # В этом backend-е ``weights`` хранит путь к MediaPipe ``.task`` bundle.
                model_path=config.weights,
                keypoint_confidence_threshold=config.keypoint_confidence_threshold,
                min_keypoint_span_pixels=config.min_keypoint_span_pixels,
                num_poses=config.mediapipe_num_poses,
                min_pose_detection_confidence=config.mediapipe_min_pose_detection_confidence,
                min_pose_presence_confidence=config.mediapipe_min_pose_presence_confidence,
                min_tracking_confidence=config.mediapipe_min_tracking_confidence,
            )
        if provider == "onnx_rtmpose":
            return OnnxRtmPoseDetectionModel(
                detector_path=config.onnx_detector_weights, pose_path=config.onnx_pose_weights, detector_type=config.onnx_person_detector,
                confidence_threshold=config.confidence_threshold,
                keypoint_confidence_threshold=config.keypoint_confidence_threshold,
                image_size=config.image_size, min_keypoint_span_pixels=config.min_keypoint_span_pixels,
            )
        # MMPose оставлен в исходниках как документированный эксперимент; в рабочем TOML он отключён.
        if provider == "mmpose":
            return MMPoseModel(
                pose2d=config.mmpose_pose2d,
                pose2d_weights=config.mmpose_pose2d_weights,
                detector=config.mmpose_detector,
                detector_weights=config.mmpose_detector_weights,
                device=config.device,
                keypoint_confidence_threshold=config.keypoint_confidence_threshold,
                min_keypoint_span_pixels=config.min_keypoint_span_pixels,
            )
        # Ошибка startup лучше молчаливого запуска не того backend-а.
        raise ValueError(
            f"Unsupported pose provider {config.provider!r}; use 'ultralytics', 'mediapipe' or 'onnx_rtmpose'"
        )
