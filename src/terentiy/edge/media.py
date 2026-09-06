from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from terentiy.edge.motion import MotionDetectionResult
from terentiy.edge.ml import PersonDetectionResult


class JpegEncoder:
    """Формирует контрольный JPEG из кадра после успешного ML-инференса."""

    def __init__(self, quality: int = 85) -> None:
        """Установить качество JPEG в диапазоне от 1 до 100."""
        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")
        self._quality = quality

    def encode(self, frame: Any, result: PersonDetectionResult) -> bytes:
        """Нанести найденные bbox и закодировать копию кадра в JPEG."""
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required to encode an ML image") from error

        image = frame.copy()
        for detection in result.detections:
            x1, y1, x2, y2 = (int(value) for value in detection.bbox_xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image, f"person {detection.confidence:.2f}", (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
        success, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
        )
        if not success:
            raise RuntimeError("OpenCV failed to encode the ML image as JPEG")
        return encoded.tobytes()


class MotionJpegEncoder:
    """Формирует отдельный JPEG с синими областями изменения кадра."""

    def __init__(self, quality: int = 85) -> None:
        """Установить качество отдельного motion JPEG от 1 до 100."""
        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")
        self._quality = quality

    def encode(self, frame: Any, result: MotionDetectionResult) -> bytes:
        """Нанести motion bbox синим цветом, не добавляя YOLO-рамки."""
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required to encode a motion image") from error

        image = frame.copy()
        for region in result.regions:
            x1, y1, x2, y2 = (int(value) for value in region.bbox_xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(
                image, f"motion {region.area_ratio:.3f}", (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2,
            )
        if not result.success:
            state = "error"
        elif not result.background_ready:
            state = "warming-up"
        else:
            state = "yes" if result.motion_present else "no"
        cv2.putText(
            image,
            f"motion: {state}; regions: {len(result.regions)}; changed: {result.changed_area_ratio:.3f}",
            (20, max(30, image.shape[0] - 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0) if result.motion_present else (160, 160, 160),
            2,
        )
        success, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
        )
        if not success:
            raise RuntimeError("OpenCV failed to encode the motion image as JPEG")
        return encoded.tobytes()


class MlDiagnosticImageWriter:
    """Сохраняет каждый обработанный ML-кадр для ручной проверки детекции."""

    def __init__(self, directory: Path) -> None:
        """Запомнить отдельный каталог диагностических изображений агента."""
        self._directory = directory

    @property
    def directory(self) -> Path:
        """Вернуть каталог, в который записываются проверочные JPEG-файлы."""
        return self._directory

    def save(
        self, jpeg: bytes, captured_at: datetime, result: PersonDetectionResult,
    ) -> Path:
        """Сохранить JPEG и отразить результат распознавания в имени файла."""
        self._directory.mkdir(parents=True, exist_ok=True)
        utc_captured_at = captured_at.astimezone(timezone.utc)
        timestamp = utc_captured_at.strftime("%Y%m%dT%H%M%S_%fZ")
        state = "person" if result.person_present else "no-person"
        max_confidence = max(
            (detection.confidence for detection in result.detections), default=0.0
        )
        filename = (
            f"{timestamp}_{state}_count-{result.person_count:02d}_"
            f"conf-{max_confidence:.3f}.jpg"
        )
        destination = self._directory / filename
        destination.write_bytes(jpeg)
        return destination


class MotionDiagnosticImageWriter:
    """Сохраняет отдельный motion JPEG до его отправки на backend."""

    def __init__(self, directory: Path) -> None:
        """Использовать общий диагностический каталог агента."""
        self._directory = directory

    def save(
        self, jpeg: bytes, captured_at: datetime, result: MotionDetectionResult,
    ) -> Path:
        """Сохранить с именем, отражающим наличие и площадь движения."""
        self._directory.mkdir(parents=True, exist_ok=True)
        timestamp = captured_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        state = "motion" if result.motion_present else "no-motion"
        filename = (
            f"{timestamp}_{state}_regions-{len(result.regions):02d}_"
            f"changed-{result.changed_area_ratio:.4f}.jpg"
        )
        destination = self._directory / filename
        destination.write_bytes(jpeg)
        return destination
