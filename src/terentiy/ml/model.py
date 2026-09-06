from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


LOGGER = logging.getLogger(__name__)


def select_inference_device(requested_device: str) -> str:
    """Выбрать CUDA/MPS при ``auto`` либо сохранить явный выбор пользователя."""
    normalized = requested_device.strip().lower()
    if normalized not in {"", "auto"}:
        return requested_device

    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class RawPersonDetection:
    """Внутренний результат конкретной модели до преобразования адаптером."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


class PersonDetectionModel(ABC):
    """Контракт конкретной модели детекции людей."""

    @property
    @abstractmethod
    def ready(self) -> bool:
        """Показать, загружена ли модель и готова ли она к инференсу."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Вернуть стабильное имя модели для событий и телеметрии."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Вернуть версию весов или сборки модели."""

    @abstractmethod
    def predict(self, image: Any) -> list[RawPersonDetection]:
        """Выполнить инференс изображения и вернуть сырые детекции людей."""


class UltralyticsYoloPersonDetectionModel(PersonDetectionModel):
    """YOLO26-детектор, возвращающий только объекты COCO-класса person."""

    PERSON_CLASS_ID = 0

    def __init__(
        self, weights: str = "yolo26m.pt", confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45, image_size: int = 640, device: str = "auto",
    ) -> None:
        """Загрузить nano-веса YOLO и сохранить параметры локального инференса."""
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("YOLO confidence threshold must be between 0 and 1")
        if not 0 <= iou_threshold <= 1:
            raise ValueError("YOLO IoU threshold must be between 0 and 1")
        if image_size <= 0:
            raise ValueError("YOLO image size must be positive")

        self._weights = weights
        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold
        self._image_size = image_size
        self._requested_device = device
        self._device = "unavailable"
        self._model: Any | None = None
        try:
            from ultralytics import YOLO

            self._device = select_inference_device(device)
            LOGGER.info(
                "Loading YOLO weights | weights=%s | requested_device=%s | selected_device=%s",
                weights, device, self._device,
            )
            # При первом запуске Ultralytics автоматически скачивает официальные
            # веса, если передано стандартное имя наподобие yolo26m.pt.
            self._model = YOLO(weights)
            LOGGER.info(
                "YOLO ready | weights=%s | person_class=%s | image_size=%s | conf=%.2f | iou=%.2f",
                weights, self.PERSON_CLASS_ID, image_size, confidence_threshold, iou_threshold,
            )
        except Exception as error:
            # Ошибка загрузки не останавливает камеру и heartbeat: ml_ready=false
            # позволит mobile отличить отсутствие модели от отсутствия человека.
            LOGGER.exception("Ultralytics YOLO initialization failed: %s", error)

    @property
    def ready(self) -> bool:
        """Показать, что библиотека и веса YOLO успешно загружены."""
        return self._model is not None

    @property
    def name(self) -> str:
        """Вернуть стабильное имя YOLO-адаптера проекта."""
        return "ultralytics-yolo-person-detector"

    @property
    def version(self) -> str:
        """Вернуть имя файла весов как версию модели для диагностики."""
        return self._weights

    @property
    def device(self) -> str:
        """Вернуть фактически выбранное устройство инференса для диагностики."""
        return self._device

    def predict(self, image: Any) -> list[RawPersonDetection]:
        """Запустить YOLO только для person и преобразовать tensor boxes в контракт."""
        if self._model is None:
            raise RuntimeError("Ultralytics YOLO model is not initialized")
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise ValueError("Model input must be an OpenCV image")

        results = self._model.predict(
            source=image,
            classes=[self.PERSON_CLASS_ID],
            conf=self._confidence_threshold,
            iou=self._iou_threshold,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            LOGGER.debug("YOLO returned no result boxes")
            return []

        boxes = results[0].boxes
        coordinates = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        return [
            RawPersonDetection(
                bbox_xyxy=tuple(float(value) for value in xyxy),
                confidence=float(confidence),
            )
            for xyxy, confidence in zip(coordinates, confidences)
        ]


class DisabledPersonDetectionModel(PersonDetectionModel):
    """Явная заглушка модели до начала реализации ML-части Stage 01."""

    @property
    def ready(self) -> bool:
        """ML пока отключен, поэтому модель не готова."""
        return False

    @property
    def name(self) -> str:
        """Вернуть техническое имя отключенной модели."""
        return "disabled"

    @property
    def version(self) -> str:
        """Вернуть отсутствие версии до подключения реальной модели."""
        return "none"

    def predict(self, image: Any) -> list[RawPersonDetection]:
        """Не выполнять фиктивный инференс и явно сообщить об отключенном ML."""
        del image
        raise RuntimeError("ML model is disabled")
