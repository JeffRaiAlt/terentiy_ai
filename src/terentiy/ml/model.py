from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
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


@dataclass(frozen=True)
class RawPoseKeypoint:
    """Одна именованная точка скелета до преобразования в edge-контракт."""

    # Имя берётся из фиксированного порядка COCO pose; это не отображаемая подпись.
    name: str
    # Координаты остаются в пикселях исходного кадра, а не нормализуются в 0..1.
    x: float
    y: float
    # Уверенность относится к конкретной точке, а не ко всему человеку.
    confidence: float


@dataclass(frozen=True)
class RawPoseDetection:
    """Скелет одного человека в независимом внутреннем контракте pose-модели."""

    confidence: float
    keypoints: list[RawPoseKeypoint]
    # Top-down backend сохраняет bbox detector-а, чтобы диагностика показывала источник позы.
    bbox_xyxy: tuple[float, float, float, float] | None = None


class PoseDetectionModel(ABC):
    """Контракт модели, возвращающей людей и именованные keypoints."""

    @property
    @abstractmethod
    def ready(self) -> bool:
        """Показать, что pose-веса успешно загружены и модель можно вызывать."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Вернуть стабильное имя реализации для журнала диагностики."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Вернуть идентификатор использованных весов pose-модели."""

    @abstractmethod
    def predict(self, image: Any) -> list[RawPoseDetection]:
        """Распознать позы на одном OpenCV-кадре без побочных эффектов."""


class FilteredPoseDetectionModel(PoseDetectionModel):
    """Базовый класс, единообразно очищающий pose-результаты любого backend-а."""

    def __init__(self, keypoint_confidence_threshold: float, min_keypoint_span_pixels: float) -> None:
        """Проверить общие пороги, одинаково применяемые к Ultralytics и MediaPipe."""
        if not 0 <= keypoint_confidence_threshold <= 1:
            raise ValueError("Pose keypoint confidence threshold must be between 0 and 1")
        if min_keypoint_span_pixels <= 0:
            raise ValueError("Pose minimum keypoint span must be positive")
        self._keypoint_confidence_threshold = keypoint_confidence_threshold
        self._min_keypoint_span_pixels = min_keypoint_span_pixels

    def _filter_people(self, people: list[RawPoseDetection]) -> list[RawPoseDetection]:
        """Убрать слабые точки и ложные узкие скелеты, сохраняя единый raw-контракт."""
        filtered_people = [
            RawPoseDetection(
                confidence=person.confidence,
                # Bbox нужен диагностике top-down pipeline и не должен теряться при фильтрации точек.
                bbox_xyxy=person.bbox_xyxy,
                keypoints=[
                    point for point in person.keypoints
                    if point.confidence >= self._keypoint_confidence_threshold
                ],
            )
            for person in people
        ]
        return [person for person in filtered_people if self._has_minimum_keypoint_span(person)]

    def _has_minimum_keypoint_span(self, person: RawPoseDetection) -> bool:
        """Проверить, что самый левый и правый keypoints разнесены достаточно далеко."""
        if not person.keypoints:
            return False
        horizontal_span = max(point.x for point in person.keypoints) - min(
            point.x for point in person.keypoints
        )
        return horizontal_span >= self._min_keypoint_span_pixels


class UltralyticsYoloPoseDetectionModel(FilteredPoseDetectionModel):
    """Ultralytics YOLO pose-модель, преобразующая COCO keypoints в имена."""

    # Порядок задан форматом COCO Keypoints, который использует стандартная pose-модель.
    KEYPOINT_NAMES = (
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle",
    )

    def __init__(self, weights: str, confidence_threshold: float,
                 keypoint_confidence_threshold: float, iou_threshold: float,
                 image_size: int, device: str, min_keypoint_span_pixels: float = 80.0) -> None:
        """Загрузить отдельные pose-веса и проверить все параметры до инференса."""
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("Pose confidence threshold must be between 0 and 1")
        if not 0 <= iou_threshold <= 1:
            raise ValueError("Pose IoU threshold must be between 0 and 1")
        if image_size <= 0:
            raise ValueError("Pose image size must be positive")
        # Общая база проверит и сохранит пороги, независимые от конкретной библиотеки.
        super().__init__(keypoint_confidence_threshold, min_keypoint_span_pixels)
        # Параметры сохраняются, чтобы каждый вызов predict был воспроизводимым.
        self._weights = weights
        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold
        self._image_size = image_size
        self._device = "unavailable"
        self._model: Any | None = None
        try:
            # Импорт ленивый: pose-ошибка не ломает person/motion контуры агента.
            from ultralytics import YOLO
            self._device = select_inference_device(device)
            LOGGER.info(
                "Loading YOLO pose weights | weights=%s | requested_device=%s | selected_device=%s",
                weights, device, self._device,
            )
            # YOLO сам определяет задачу pose по указанным весам.
            self._model = YOLO(weights)
        except Exception as error:
            LOGGER.exception("Ultralytics YOLO pose initialization failed: %s", error)

    @property
    def ready(self) -> bool:
        """Вернуть факт успешной загрузки отдельной pose-модели."""
        return self._model is not None

    @property
    def name(self) -> str:
        """Вернуть стабильное имя pose-реализации для логов."""
        return "ultralytics-yolo-pose-detector"

    @property
    def version(self) -> str:
        """Использовать имя файла весов в качестве доступной версии модели."""
        return self._weights

    def predict(self, image: Any) -> list[RawPoseDetection]:
        """Выполнить pose-инференс и назвать каждую возвращённую точку скелета."""
        if self._model is None:
            raise RuntimeError("Ultralytics YOLO pose model is not initialized")
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise ValueError("Pose model input must be an OpenCV image")
        # Pose-веса уже предназначены для людей, поэтому classes-фильтр не нужен.
        results = self._model.predict(
            source=image, conf=self._confidence_threshold, iou=self._iou_threshold,
            imgsz=self._image_size, device=self._device, verbose=False,
        )
        if not results or results[0].keypoints is None:
            return []
        # ``xy`` содержит пиксельные координаты, пригодные для подписи на JPEG.
        coordinates = results[0].keypoints.xy.detach().cpu().tolist()
        confidence_tensor = results[0].keypoints.conf
        confidences = (confidence_tensor.detach().cpu().tolist() if confidence_tensor is not None
                       else [[0.0] * len(self.KEYPOINT_NAMES) for _ in coordinates])
        boxes = getattr(results[0], "boxes", None)
        person_confidences = (boxes.conf.detach().cpu().tolist()
                              if boxes is not None and boxes.conf is not None
                              else [0.0] * len(coordinates))
        detected_people = [
            RawPoseDetection(
                confidence=float(person_confidences[index]),
                keypoints=[
                    RawPoseKeypoint(
                        name=self.KEYPOINT_NAMES[keypoint_index], x=float(point[0]),
                        y=float(point[1]), confidence=float(confidences[index][keypoint_index]),
                    )
                    for keypoint_index, point in enumerate(points[:len(self.KEYPOINT_NAMES)])
                ],
            )
            for index, points in enumerate(coordinates)
        ]
        # У настоящего человека keypoints распределены по ширине тела, у тряпки — почти в линии.
        return self._filter_people(detected_people)


class MediaPipePoseLandmarkerModel(FilteredPoseDetectionModel):
    """MediaPipe Pose Landmarker, приведённый к тому же raw pose-контракту, что YOLO."""

    # Порядок совпадает с официальным перечислением 33 MediaPipe PoseLandmark.
    KEYPOINT_NAMES = (
        "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
        "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
        "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
        "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
        "right_heel", "left_foot_index", "right_foot_index",
    )

    def __init__(
        self, model_path: str, keypoint_confidence_threshold: float,
        min_keypoint_span_pixels: float, num_poses: int,
        min_pose_detection_confidence: float, min_pose_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        """Загрузить локальный MediaPipe ``.task`` bundle и настроить IMAGE-инференс."""
        super().__init__(keypoint_confidence_threshold, min_keypoint_span_pixels)
        if num_poses < 1:
            raise ValueError("MediaPipe num_poses must be at least 1")
        for parameter_name, parameter_value in {
            "detection": min_pose_detection_confidence,
            "presence": min_pose_presence_confidence,
            "tracking": min_tracking_confidence,
        }.items():
            if not 0 <= parameter_value <= 1:
                raise ValueError(f"MediaPipe {parameter_name} confidence must be between 0 and 1")
        self._model_path = model_path
        self._landmarker: Any | None = None
        self._mediapipe: Any | None = None
        # MediaPipe Task API принимает только bundle с внутренними TFLite-моделями.
        asset_path = Path(model_path)
        if asset_path.suffix.lower() != ".task":
            LOGGER.error(
                "MediaPipe pose model must be a .task bundle | path=%s | hint=set weights to pose_landmarker_*.task",
                model_path,
            )
            return
        # Ранняя проверка не даёт MediaPipe выводить огромный список файлов неверного архива.
        if not asset_path.is_file():
            LOGGER.error("MediaPipe pose .task bundle was not found | path=%s", model_path)
            return
        try:
            # Ленивая зависимость сохраняет возможность пользоваться YOLO без MediaPipe.
            import mediapipe as mp
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                # Каждый кадр камеры обрабатывается независимо, как и текущий YOLO pipeline.
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_poses=num_poses,
                min_pose_detection_confidence=min_pose_detection_confidence,
                min_pose_presence_confidence=min_pose_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            self._mediapipe = mp
            LOGGER.info("MediaPipe Pose Landmarker ready | model=%s | max_poses=%s", model_path, num_poses)
        except Exception as error:
            LOGGER.exception("MediaPipe Pose Landmarker initialization failed: %s", error)

    @property
    def ready(self) -> bool:
        """Вернуть готовность загруженного MediaPipe task bundle."""
        return self._landmarker is not None

    @property
    def name(self) -> str:
        """Вернуть техническое имя backend-а для edge-лога."""
        return "mediapipe-pose-landmarker"

    @property
    def version(self) -> str:
        """Использовать путь к локальному bundle как доступный идентификатор версии."""
        return self._model_path

    def predict(self, image: Any) -> list[RawPoseDetection]:
        """Преобразовать нормализованные MediaPipe landmarks в пиксели OpenCV-кадра."""
        if self._landmarker is None or self._mediapipe is None:
            raise RuntimeError("MediaPipe Pose Landmarker is not initialized")
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise ValueError("MediaPipe pose input must be an OpenCV image")
        height, width = image.shape[:2]
        # OpenCV выдаёт BGR, а MediaPipe Image в этом режиме принимает RGB_SRGB.
        rgb_image = image[:, :, ::-1].copy()
        media_image = self._mediapipe.Image(
            image_format=self._mediapipe.ImageFormat.SRGB, data=rgb_image
        )
        result = self._landmarker.detect(media_image)
        people: list[RawPoseDetection] = []
        for landmarks in result.pose_landmarks:
            raw_keypoints = [
                RawPoseKeypoint(
                    name=self.KEYPOINT_NAMES[index],
                    x=float(landmark.x) * width,
                    y=float(landmark.y) * height,
                    # Видимость и presence по документации независимы; берём консервативный минимум.
                    confidence=min(
                        value for value in (landmark.visibility, landmark.presence)
                        if value is not None
                    ) if landmark.visibility is not None or landmark.presence is not None else 1.0,
                )
                for index, landmark in enumerate(landmarks[:len(self.KEYPOINT_NAMES)])
            ]
            # MediaPipe не отдаёт общий pose score; средняя confidence полезна только для журнала.
            person_confidence = (
                sum(point.confidence for point in raw_keypoints) / len(raw_keypoints)
                if raw_keypoints else 0.0
            )
            people.append(RawPoseDetection(confidence=person_confidence, keypoints=raw_keypoints))
        return self._filter_people(people)


class OnnxRtmPoseDetectionModel(FilteredPoseDetectionModel):
    """ONNX Runtime pipeline: YOLO person boxes -> cropped RTMPose SimCC keypoints."""

    # RTMPose body-17 использует тот же порядок COCO, что и YOLO pose.
    KEYPOINT_NAMES = UltralyticsYoloPoseDetectionModel.KEYPOINT_NAMES

    def __init__(self, detector_path: str, pose_path: str, detector_type: str, confidence_threshold: float,
                 keypoint_confidence_threshold: float, image_size: int,
                 min_keypoint_span_pixels: float) -> None:
        """Загрузить два ONNX-файла; CUDA выбирается Runtime-ом, CPU остаётся безопасным fallback."""
        super().__init__(keypoint_confidence_threshold, min_keypoint_span_pixels)
        self._detector_path, self._pose_path, self._detector_type = detector_path, pose_path, detector_type
        self._confidence_threshold, self._image_size = confidence_threshold, image_size
        self._detector: Any | None = None
        self._pose: Any | None = None
        try:
            import onnxruntime as ort
            # PyTorch уже содержит CUDA DLL; Runtime сам останется на CPU, если provider недоступен.
            try:
                import torch
                preload = getattr(ort, "preload_dlls", None)
                if preload is not None:
                    preload(directory=str(Path(torch.__file__).parent / "lib"))
            except Exception:
                LOGGER.debug("ONNX Runtime CUDA DLL preload skipped", exc_info=True)
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._detector = ort.InferenceSession(detector_path, providers=providers)
            self._pose = ort.InferenceSession(pose_path, providers=providers)
            LOGGER.info("ONNX RTMPose ready | detector=%s | pose=%s | providers=%s",
                        detector_path, pose_path, self._pose.get_providers())
        except Exception as error:
            LOGGER.exception("ONNX RTMPose initialization failed: %s", error)

    @property
    def ready(self) -> bool:
        return self._detector is not None and self._pose is not None

    @property
    def name(self) -> str:
        return "onnx-yolo-rtmpose"

    @property
    def version(self) -> str:
        return f"{Path(self._detector_path).name}+{Path(self._pose_path).name}"

    def _detect_people(self, image: Any) -> list[RawPersonDetection]:
        """Подготовить BGR кадр для YOLO ONNX и вернуть только COCO class 0 (person)."""
        import cv2
        import numpy as np
        height, width = image.shape[:2]
        scale = min(self._image_size / width, self._image_size / height)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)))
        canvas = np.full((self._image_size, self._image_size, 3), 114, dtype=np.uint8)
        top, left = (self._image_size - resized.shape[0]) // 2, (self._image_size - resized.shape[1]) // 2
        canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        if self._detector_type == "rtmdet":
            # RTMDet ONNX уже содержит NMS и возвращает [x1,y1,x2,y2,score] в pixel coordinates.
            normalized = (canvas.astype(np.float32) - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]
            tensor = normalized.transpose(2, 0, 1)[None].astype(np.float32)
            output = self._detector.run(None, {self._detector.get_inputs()[0].name: tensor})[0][0]
            return [RawPersonDetection(((float(x1)-left)/scale, (float(y1)-top)/scale,
                                        (float(x2)-left)/scale, (float(y2)-top)/scale), float(score))
                    for x1, y1, x2, y2, score in output if float(score) >= self._confidence_threshold]
        output = self._detector.run(None, {self._detector.get_inputs()[0].name: tensor})[0][0]
        people = []
        for x1, y1, x2, y2, confidence, class_id in output:
            if int(class_id) != 0 or float(confidence) < self._confidence_threshold:
                continue
            people.append(RawPersonDetection(((float(x1) - left) / scale, (float(y1) - top) / scale,
                                               (float(x2) - left) / scale, (float(y2) - top) / scale), float(confidence)))
        return people

    def _predict_person_pose(self, image: Any, detection: RawPersonDetection) -> RawPoseDetection:
        """Вырезать bbox YOLO, подать его RTMPose и вернуть точки в координатах исходного кадра."""
        import cv2
        import numpy as np
        height, width = image.shape[:2]
        x1, y1, x2, y2 = detection.bbox_xyxy
        # Padding сохраняет плечи/таз у человека, которого bbox YOLO обрезал слишком плотно.
        pad_x, pad_y = (x2 - x1) * 0.125, (y2 - y1) * 0.125
        x1, y1, x2, y2 = max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)
        crop = image[round(y1):round(y2), round(x1):round(x2)]
        if crop.size == 0:
            return RawPoseDetection(detection.confidence, [], detection.bbox_xyxy)
        # SDK bundle задаёт вход RTMPose 192x256, RGB и стандартную нормализацию ImageNet.
        pose_image = cv2.resize(crop, (192, 256))[:, :, ::-1].astype(np.float32)
        pose_image = (pose_image - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        tensor = pose_image.transpose(2, 0, 1)[None].astype(np.float32)
        simcc_x, simcc_y = self._pose.run(None, {self._pose.get_inputs()[0].name: tensor})
        points = []
        for index, (x_scores, y_scores) in enumerate(zip(simcc_x[0], simcc_y[0])):
            x_index, y_index = int(np.argmax(x_scores)), int(np.argmax(y_scores))
            confidence = float(np.sqrt(float(np.max(x_scores)) * float(np.max(y_scores))))
            points.append(RawPoseKeypoint(self.KEYPOINT_NAMES[index],
                x1 + (x_index / 2.0) * (x2 - x1) / 192.0,
                y1 + (y_index / 2.0) * (y2 - y1) / 256.0, confidence))
        return RawPoseDetection(detection.confidence, points, detection.bbox_xyxy)

    def predict(self, image: Any) -> list[RawPoseDetection]:
        """Использовать bbox YOLO одного кадра как входы RTMPose для всех найденных людей."""
        if not self.ready:
            raise RuntimeError("ONNX RTMPose sessions are not initialized")
        return self._filter_people([self._predict_person_pose(image, person) for person in self._detect_people(image)])


class MMPoseModel(FilteredPoseDetectionModel):
    """Адаптер MMPose top-down pipeline к общему raw pose-контракту проекта."""

    def __init__(
        self, pose2d: str, pose2d_weights: str, detector: str, detector_weights: str,
        device: str, keypoint_confidence_threshold: float, min_keypoint_span_pixels: float,
    ) -> None:
        """Создать MMPoseInferencer с preset-ом или с локальными custom config/checkpoint."""
        super().__init__(keypoint_confidence_threshold, min_keypoint_span_pixels)
        # Alias/config обязателен: без него MMPose не знает, какую схему keypoints применять.
        if not pose2d.strip():
            raise ValueError("MMPose pose2d model alias or config path must not be empty")
        self._pose2d = pose2d
        self._pose2d_weights = pose2d_weights
        self._inferencer: Any | None = None
        self._keypoint_names: tuple[str, ...] = ()
        try:
            # Импорт ленивый: остальные backend-ы запускаются без тяжёлого OpenMMLab stack.
            from mmpose.apis import MMPoseInferencer
            # Пустые optional paths не передаём, чтобы inferencer применил preset по умолчанию.
            arguments: dict[str, Any] = {"pose2d": pose2d, "device": device}
            if pose2d_weights:
                arguments["pose2d_weights"] = pose2d_weights
            if detector:
                arguments["det_model"] = detector
            if detector_weights:
                arguments["det_weights"] = detector_weights
            self._inferencer = MMPoseInferencer(**arguments)
            # Dataset metadata задаёт имена для COCO, WholeBody и custom MMPose схем.
            self._keypoint_names = self._read_keypoint_names()
            LOGGER.info(
                "MMPose ready | pose2d=%s | pose_weights=%s | detector=%s | keypoints=%s",
                pose2d, pose2d_weights or "preset", detector or "preset", len(self._keypoint_names),
            )
        except Exception as error:
            LOGGER.exception("MMPose initialization failed: %s", error)

    @property
    def ready(self) -> bool:
        """Сообщить, что MMPose pose и detector pipeline успешно создан."""
        return self._inferencer is not None

    @property
    def name(self) -> str:
        """Вернуть имя backend-а, отличимое от YOLO и MediaPipe в логах."""
        return "mmpose"

    @property
    def version(self) -> str:
        """Вернуть checkpoint либо alias как доступный идентификатор версии модели."""
        return self._pose2d_weights or self._pose2d

    def _read_keypoint_names(self) -> tuple[str, ...]:
        """Получить ordered keypoint names из metadata выбранной MMPose dataset-схемы."""
        if self._inferencer is None:
            return ()
        # В MMPose 1.x unified ``MMPoseInferencer`` кладёт выбранный 2D backend в ``inferencer``.
        # Старое имя ``pose2d_inferencer`` оставлено как fallback для совместимости с другим API.
        pose2d_inferencer = getattr(self._inferencer, "inferencer", None)
        if pose2d_inferencer is None:
            pose2d_inferencer = getattr(self._inferencer, "pose2d_inferencer", None)
        model = getattr(pose2d_inferencer, "model", None)
        metadata = getattr(model, "dataset_meta", {})
        if not isinstance(metadata, dict):
            return ()
        # MMPose 1.3.2 называет это поле ``keypoint_id2name``: ``0 -> nose`` и т. д.
        # ``keypoint_name`` поддерживаем для custom config-ов с более простым форматом metadata.
        names = metadata.get("keypoint_id2name", metadata.get("keypoint_name", ()))
        if isinstance(names, dict):
            # Config MMPose хранит mapping ``индекс -> имя``; сортировка восстанавливает порядок.
            return tuple(str(names[index]) for index in sorted(names))
        return tuple(str(name) for name in names)

    def predict(self, image: Any) -> list[RawPoseDetection]:
        """Выполнить top-down inference и привести предсказания MMPose к raw keypoints."""
        if self._inferencer is None:
            raise RuntimeError("MMPose inferencer is not initialized")
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise ValueError("MMPose pose input must be an OpenCV image")
        # API возвращает generator даже для одного ndarray; берём единственный result кадра.
        result = next(self._inferencer(image, return_vis=False, show=False))
        prediction_batches = result.get("predictions", [])
        instances = prediction_batches[0] if prediction_batches else []
        people: list[RawPoseDetection] = []
        for instance in instances:
            coordinates = instance.get("keypoints", [])
            scores = instance.get("keypoint_scores", [])
            raw_keypoints = [
                RawPoseKeypoint(
                    # Custom model без metadata остаётся диагностируемым по стабильному индексу.
                    name=(self._keypoint_names[index] if index < len(self._keypoint_names)
                          else f"keypoint_{index}"),
                    x=float(point[0]),
                    y=float(point[1]),
                    confidence=float(scores[index]) if index < len(scores) else 0.0,
                )
                for index, point in enumerate(coordinates)
            ]
            # Detector score не всегда есть; средняя point confidence сохраняет полезную диагностику.
            person_confidence = float(instance.get("bbox_score", 0.0))
            if not person_confidence and raw_keypoints:
                person_confidence = sum(point.confidence for point in raw_keypoints) / len(raw_keypoints)
            people.append(RawPoseDetection(confidence=person_confidence, keypoints=raw_keypoints))
        return self._filter_people(people)
