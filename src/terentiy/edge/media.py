from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from terentiy.edge.motion import MotionDetectionResult
from terentiy.edge.ml import PersonDetectionResult
from terentiy.edge.pose import PoseDetectionResult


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


class PoseJpegEncoder:
    """Создаёт кадр с номерами keypoints и крупной легендой в правой колонке."""

    SKELETON_EDGES = (
        ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    )

    def __init__(self, quality: int = 85) -> None:
        """Проверить качество будущего JPEG один раз при создании кодировщика."""
        if not 1 <= quality <= 100:
            raise ValueError("Pose JPEG quality must be between 1 and 100")
        self._quality = quality

    def encode(self, frame: Any, result: PoseDetectionResult) -> bytes:
        """Создать JPEG: цифры на точках, расшифровка с координатами — справа."""
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("OpenCV is required to encode a pose image") from error
        # Нумерация общая для кадра, поэтому номер на точке однозначно находит строку справа.
        numbered_points = [
            (person_index, point)
            for person_index, person in enumerate(result.people, start=1)
            for point in person.keypoints
        ]
        # Каждая строка достаточно высокая для крупного, читаемого текста.
        line_height = 30
        # Заголовок и внутренние отступы занимают ещё две строки.
        legend_height = 25 + line_height * (len(numbered_points) + 1)
        # Если точек много, увеличиваем холст вниз, а не накладываем подписи друг на друга.
        image_height = max(frame.shape[0], legend_height)
        # Белая правая колонка вмещает полные названия ключевых точек и координаты.
        # Ширина покрывает заголовок и длинные названия вроде ``right_shoulder``.
        legend_width = 620
        # Новый canvas гарантирует, что исходный кадр не изменится для остальных контуров.
        image = np.full((image_height, frame.shape[1] + legend_width, 3), 255, dtype=frame.dtype)
        # Копируем исходное изображение только в левую часть диагностического JPEG.
        image[:frame.shape[0], :frame.shape[1]] = frame
        # Рамки person detector-а показываем даже если pose не вернула ни одной точки.
        for person in result.person_boxes:
            x1, y1, x2, y2 = (round(value) for value in person.bbox_xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 255), 3)
            label = f"track #{person.track_id}" if person.track_id is not None else "person"
            cv2.putText(image, label, (x1, max(28, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 2, cv2.LINE_AA)
        # Для не-top-down provider-ов сохраняем его собственный bbox как fallback диагностики.
        for person_index, person in enumerate(result.people, start=1):
            if person.bbox_xyxy is None or result.person_boxes:
                continue
            x1, y1, x2, y2 = (round(value) for value in person.bbox_xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 255), 3)
            label = f"track #{person.track_id}" if person.track_id is not None else f"P{person_index}"
            cv2.putText(image, label, (x1, max(28, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 2, cv2.LINE_AA)
            points_by_name = {point.name: point for point in person.keypoints}
            for start, end in self.SKELETON_EDGES:
                start_point, end_point = points_by_name.get(start), points_by_name.get(end)
                if start_point is not None and end_point is not None:
                    cv2.line(image, (round(start_point.x), round(start_point.y)),
                             (round(end_point.x), round(end_point.y)), (0, 220, 255), 2, cv2.LINE_AA)
        # Серый фон под незаполненной нижней частью кадра отделяет её от белой легенды.
        if image_height > frame.shape[0]:
            image[frame.shape[0]:, :frame.shape[1]] = (245, 245, 245)
        # Вертикальная линия визуально разделяет камеру и список точек.
        cv2.line(image, (frame.shape[1], 0), (frame.shape[1], image_height), (80, 80, 80), 2)
        # Крупный заголовок объясняет формат каждой строки списка.
        cv2.putText(
            image, "POSE KEYPOINTS: number / name / x, y / confidence",
            (frame.shape[1] + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2,
            cv2.LINE_AA,
        )
        # Пустой результат — успешная детекция без человека, а не сбой отрисовки.
        if not numbered_points:
            cv2.putText(
                image, "NO PEOPLE DETECTED", (frame.shape[1] + 14, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 2, cv2.LINE_AA,
            )
            cv2.putText(
                image, "There are no keypoints for this frame.", (frame.shape[1] + 14, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (70, 70, 70), 2, cv2.LINE_AA,
            )
        for point_number, (person_index, point) in enumerate(numbered_points, start=1):
            # Целые пиксели нужны OpenCV; исходные float сохраняются для подписи справа.
            x, y = round(point.x), round(point.y)
            # Зелёный означает видимую точку, оранжевый — нулевую confidence модели.
            color = (0, 180, 0) if point.confidence > 0 else (0, 140, 255)
            # Белый круг и тёмная обводка делают номер различимым на светлом и тёмном фоне.
            cv2.circle(image, (x, y), 13, (255, 255, 255), -1)
            cv2.circle(image, (x, y), 13, color, 3)
            # Цифра заменяет длинную подпись рядом с точкой и не перекрывает соседние точки.
            number_size, _ = cv2.getTextSize(str(point_number), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.putText(
                image, str(point_number), (x - number_size[0] // 2, y + number_size[1] // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA,
            )
            # Каждая легенда остаётся на собственной строке в правой колонке.
            line_y = 28 + line_height * point_number
            legend = (
                f"{point_number:02d}. P{person_index} {point.name}: "
                f"({point.x:.0f}, {point.y:.0f}), conf {point.confidence:.2f}"
            )
            cv2.putText(
                image, legend, (frame.shape[1] + 14, line_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, color, 2, cv2.LINE_AA,
            )
        success, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
        )
        if not success:
            raise RuntimeError("OpenCV failed to encode the pose image as JPEG")
        return encoded.tobytes()


class PoseDiagnosticImageWriter:
    """Сохраняет pose-JPEG и сразу удаляет файлы старше заданного лимита."""

    def __init__(self, directory: Path, max_images: int) -> None:
        """Запомнить узкий каталог pose-диагностики и проверить лимит хранения."""
        if max_images < 1:
            raise ValueError("Pose diagnostic max_images must be at least 1")
        self._directory = directory
        self._max_images = max_images

    def save(self, jpeg: bytes, captured_at: datetime, result: PoseDetectionResult) -> Path:
        """Записать JPEG, затем оставить в каталоге только последние ``max_images`` файлов."""
        self._directory.mkdir(parents=True, exist_ok=True)
        timestamp = captured_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        # Имя пригодно для прямой ссылки из лога и несёт минимальный контекст кадра.
        destination = self._directory / f"{timestamp}_pose_people-{len(result.people):02d}.jpg"
        destination.write_bytes(jpeg)
        # Сортировка по имени корректна, потому что имя начинается с UTC timestamp.
        images = sorted(self._directory.glob("*_pose_people-*.jpg"))
        # Удаляем только собственные pose-файлы, не затрагивая ML/motion изображения.
        for stale_path in images[:-self._max_images]:
            stale_path.unlink()
        return destination
