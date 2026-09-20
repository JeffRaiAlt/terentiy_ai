"""Factory for interchangeable person detectors."""

from terentiy.common.config import MlConfig
from terentiy.ml.model import OnnxRtmDetPersonDetectionModel, PersonDetectionModel, UltralyticsYoloPersonDetectionModel


def create_person_detector(config: MlConfig) -> PersonDetectionModel:
    provider = config.provider.strip().lower()
    if provider == "ultralytics":
        return UltralyticsYoloPersonDetectionModel(config.weights, config.confidence_threshold, config.iou_threshold, config.image_size, config.device)
    if provider == "rtmdet":
        return OnnxRtmDetPersonDetectionModel(config.weights, config.confidence_threshold, config.image_size)
    raise ValueError(f"Unsupported person detector provider {config.provider!r}; use 'ultralytics' or 'rtmdet'")
