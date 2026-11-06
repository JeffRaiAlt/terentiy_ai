"""Нейтральные контракты person/pose inference и адаптеры конкретных библиотек.

``ServerFrameAnalyzer`` видит только PersonCandidate/PoseCandidate. Добавление
новой ML-библиотеки ограничивается новым adapter-ом и factory-map: правила,
tracking, JSON и очередь не меняются.
"""

from __future__ import annotations

import os
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from terentiy_server.config.settings import PersonModelConfig, PoseModelConfig
from terentiy_server.domain.types import OnnxPersonDetector, PersonProvider, PoseProvider


_WINDOWS_DLL_DIRECTORY_HANDLES: list[object] = []


def _prepare_onnx_cuda_runtime() -> None:
    """Make locally installed CUDA/cuDNN DLLs visible before importing ORT.

    The score batch files already add these directories to ``PATH``. The
    long-running worker can instead be launched directly by an IDE or service
    and so does not inherit the batch-local environment. ONNX Runtime loads
    cuDNN lazily, on the first CUDA convolution.
    """
    if os.name != "nt":
        return

    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib",
        *sorted((program_files / "NVIDIA GPU Computing Toolkit" / "CUDA").glob("v*/bin/x64"), reverse=True),
        *sorted((program_files / "NVIDIA" / "CUDNN").glob("v*/bin/*/x64"), reverse=True),
    ]
    directories: list[str] = []
    for directory in candidates:
        resolved = str(directory)
        if directory.is_dir() and resolved not in directories:
            directories.append(resolved)

    # Keep handles alive for the lifetime of ONNX Runtime sessions.
    for directory in directories:
        _WINDOWS_DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(directory))

    # cuDNN can load its companion DLLs by name. Preserve the same precedence
    # as the validated score launchers: PyTorch, CUDA Toolkit, then cuDNN.
    if directories:
        os.environ["PATH"] = os.pathsep.join([*directories, os.environ.get("PATH", "")])


COCO_KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)
MEDIAPIPE_KEYPOINT_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)


@dataclass(frozen=True)
class ProviderKeypoint:
    """Именованная keypoint в пикселях изображения, возвращаемая adapter-ом."""
    name: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class PersonCandidate:
    """Нормализованный bbox человека от person-provider."""
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class PoseCandidate:
    """Нормализованная pose; bbox optional для provider без детектора bbox."""
    bbox_xyxy: tuple[float, float, float, float] | None
    confidence: float
    keypoints: tuple[ProviderKeypoint, ...]


class PersonDetector(ABC):
    """Контракт person adapter: имя для диагностики и детекция bbox."""
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def detect(self, image: Any) -> list[PersonCandidate]: ...


class PoseDetector(ABC):
    """Контракт pose adapter: имя для диагностики и именованные keypoints."""
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def detect(self, image: Any) -> list[PoseCandidate]: ...


def _bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return intersection-over-union for two XYXY bounding boxes."""
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _non_maximum_suppression(
    candidates: list[PersonCandidate], iou_threshold: float,
) -> list[PersonCandidate]:
    """Keep the highest-confidence bbox from each overlapping person group."""
    kept: list[PersonCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        if all(_bbox_iou(candidate.bbox_xyxy, item.bbox_xyxy) <= iou_threshold for item in kept):
            kept.append(candidate)
    return kept


def _require_file(path: Path, label: str) -> None:
    """Дать короткую детерминированную ошибку до импорта/запуска ML backend."""
    if not path.is_file():
        raise RuntimeError(f"Required {label} weights were not found: {path}")


def _select_device(requested: str) -> str:
    """Сохранить явный device; ``auto`` выбрать только для PyTorch provider.

    ONNX adapter самостоятельно задаёт execution providers, поэтому этот helper
    не должен подменять его выбор CUDA/CPU.
    """
    if requested.strip().lower() not in {"", "auto"}:
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


def _onnx_execution_providers(requested: str) -> list[str]:
    """Вернуть порядок ONNX Runtime providers согласно ML device.

    ``cpu`` остаётся явным безопасным режимом. Для ``cuda``/``cuda:0`` и
    ``auto`` сначала пробуется CUDA, а CPU остаётся штатным fallback, если
    GPU недоступна или конкретная ONNX-модель не поддерживает её execution
    provider.
    """
    normalized = requested.strip().lower()
    if normalized == "cpu":
        return ["CPUExecutionProvider"]
    if normalized in {"", "auto"} or normalized.startswith("cuda"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    raise ValueError(f"Unsupported ONNX device: {requested!r}; use cpu, auto or cuda[:N]")


class UltralyticsPersonDetector(PersonDetector):
    """Adapter Ultralytics YOLO person class (COCO class 0)."""
    def __init__(self, config: PersonModelConfig, device: str) -> None:
        _require_file(config.weights, "Ultralytics person")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Install the 'ml-ultralytics' extra for provider ultralytics") from error
        self.config, self.device, self.model = config, _select_device(device), YOLO(str(config.weights))

    @property
    def name(self) -> str: return "ultralytics-yolo-person"

    def detect(self, image: Any) -> list[PersonCandidate]:
        result = self.model.predict(image, classes=[0], conf=self.config.confidence_threshold, iou=self.config.iou_threshold, imgsz=self.config.image_size, device=self.device, verbose=False)[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None: return []
        return [PersonCandidate(tuple(map(float, box)), float(score)) for box, score in zip(_as_list(boxes.xyxy), _as_list(boxes.conf)) if len(box) == 4]


class OnnxRtmdetPersonDetector(PersonDetector):
    """Adapter ONNX RTMDet с letterbox preprocessing и обратным масштабированием."""
    def __init__(self, config: PersonModelConfig, device: str) -> None:
        _require_file(config.weights, "RTMDet")
        try:
            _prepare_onnx_cuda_runtime()
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install the 'ml-onnx' extra for provider rtmdet") from error
        self.config = config
        self.session = ort.InferenceSession(
            str(config.weights), providers=_onnx_execution_providers(device),
        )

    @property
    def name(self) -> str: return "onnx-rtmdet-person"

    def detect(self, image: Any) -> list[PersonCandidate]:
        # Letterbox сохраняет пропорции кадра; после inference left/top и scale
        # убираются, чтобы единый контракт всегда был в координатах исходного JPEG.
        import cv2
        import numpy as np
        height, width = image.shape[:2]; size = self.config.image_size; scale = min(size / width, size / height)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8); top, left = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
        canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        tensor = ((canvas.astype(np.float32) - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]).transpose(2, 0, 1)[None].astype(np.float32)
        output = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0][0]
        candidates = [PersonCandidate(((float(x1)-left)/scale, (float(y1)-top)/scale, (float(x2)-left)/scale, (float(y2)-top)/scale), float(score)) for x1, y1, x2, y2, score in output if float(score) >= self.config.confidence_threshold]
        return _non_maximum_suppression(candidates, self.config.iou_threshold)


class OnnxDFinePersonDetector(PersonDetector):
    """Official D-FINE deployment graph: RGB images + sizes -> labels/boxes/scores.

    Uses black letterboxing as in upstream onnx_inf.py. Labels are contiguous
    COCO indices (person=0), before COCO category remapping. D-FINE is NMS-free;
    config.iou_threshold is intentionally unused.
    """

    def __init__(self, config: PersonModelConfig, device: str) -> None:
        _require_file(config.weights, "D-FINE ONNX")
        try:
            _prepare_onnx_cuda_runtime()
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install the 'ml-onnx' extra for provider dfine") from error
        self.config = config
        providers = _onnx_execution_providers(device)
        options = [{} for _ in providers]
        if device.strip().lower().startswith("cuda:"):
            options[0] = {"device_id": int(device.strip().split(":", 1)[1])}
        self.session = ort.InferenceSession(
            str(config.weights), providers=providers, provider_options=options,
        )
        inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = {item.name for item in self.session.get_outputs()}
        if set(inputs) != {"images", "orig_target_sizes"} or not {"labels", "boxes", "scores"} <= outputs:
            raise ValueError("D-FINE requires the official ONNX export with images/orig_target_sizes inputs and labels/boxes/scores outputs")
        shape = inputs["images"].shape
        if len(shape) != 4 or any(isinstance(dim, int) and dim != config.image_size for dim in shape[2:]):
            raise ValueError(f"D-FINE image_size={config.image_size} does not match ONNX input {shape}")
        if inputs["images"].type != "tensor(float)" or inputs["orig_target_sizes"].type != "tensor(int64)":
            raise ValueError("D-FINE expects float32 images and int64 orig_target_sizes")
        active = self.session.get_providers()
        logger = logging.getLogger(__name__)
        logger.info("D-FINE ready | weights=%s | requested_device=%s | providers=%s", config.weights, device, active)
        if device.strip().lower().startswith("cuda") and "CUDAExecutionProvider" not in active:
            logger.warning("D-FINE CUDA unavailable; using CPU fallback")

    @property
    def name(self) -> str:
        return "onnx-dfine-person"

    def detect(self, image: Any) -> list[PersonCandidate]:
        import cv2
        import numpy as np

        height, width = image.shape[:2]
        size = self.config.image_size
        scale = min(size / width, size / height)
        resized_width, resized_height = max(1, int(width * scale)), max(1, int(height * scale))
        left, top = (size - resized_width) // 2, (size - resized_height) // 2
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[top:top + resized_height, left:left + resized_width] = cv2.resize(image, (resized_width, resized_height))
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        labels, boxes, scores = self.session.run(
            ["labels", "boxes", "scores"],
            {"images": tensor, "orig_target_sizes": np.array([[size, size]], dtype=np.int64)},
        )
        candidates = []
        for label, box, score in zip(labels[0], boxes[0], scores[0]):
            if int(label) != 0 or not np.isfinite(score) or score < self.config.confidence_threshold or not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = map(float, box)
            bbox = (
                max(0.0, min(width, (x1 - left) * width / resized_width)),
                max(0.0, min(height, (y1 - top) * height / resized_height)),
                max(0.0, min(width, (x2 - left) * width / resized_width)),
                max(0.0, min(height, (y2 - top) * height / resized_height)),
            )
            if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                candidates.append(PersonCandidate(bbox, float(score)))
        return candidates


class RFDetrLargePersonDetector(PersonDetector):
    """Local RF-DETR Large COCO checkpoint; RGB inference, original XYXY output.

    RF-DETR uses COCO category IDs (person=1), unlike YOLO/D-FINE's person=0.
    The SDK owns resize/normalization and coordinate restoration. No NMS.
    """

    def __init__(self, config: PersonModelConfig, device: str) -> None:
        _require_file(config.weights, "RF-DETR Large")
        if config.image_size <= 0 or config.image_size % 32:
            raise ValueError("RF-DETR Large image_size must be a positive multiple of 32 (native resolution: 704)")
        try:
            from rfdetr import RFDETRLarge
        except ImportError as error:
            raise RuntimeError("Install the 'ml-rfdetr' extra for provider rfdetr_large") from error
        self.config, self.device = config, _select_device(device)
        self.model = RFDETRLarge(
            pretrain_weights=str(config.weights), device=self.device,
            resolution=config.image_size,
        )
        # Eager inference avoids a compilation pause and duplicate training weights.
        self.model.inference(compile=False, inplace=True)
        logging.getLogger(__name__).info(
            "RF-DETR Large ready | weights=%s | device=%s | image_size=%s",
            config.weights, self.device, config.image_size,
        )

    @property
    def name(self) -> str:
        return "rfdetr-large-person"

    def detect(self, image: Any) -> list[PersonCandidate]:
        import numpy as np

        height, width = image.shape[:2]
        result = self.model.predict(
            np.ascontiguousarray(image[:, :, ::-1]),
            threshold=self.config.confidence_threshold, include_source_image=False,
        )
        people = []
        for box, score, class_id in zip(result.xyxy, result.confidence, result.class_id):
            if int(class_id) != 1 or not np.isfinite(score) or score < self.config.confidence_threshold or not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = map(float, box)
            bbox = (max(0.0, min(width, x1)), max(0.0, min(height, y1)),
                    max(0.0, min(width, x2)), max(0.0, min(height, y2)))
            if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                people.append(PersonCandidate(bbox, float(score)))
        return people


class UltralyticsPoseDetector(PoseDetector):
    """Adapter Ultralytics YOLO Pose, сопоставляющий 17 COCO keypoints с именами."""
    def __init__(self, config: PoseModelConfig, device: str) -> None:
        _require_file(config.weights, "Ultralytics pose")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Install the 'ml-ultralytics' extra for provider ultralytics") from error
        self.config, self.device, self.model = config, _select_device(device), YOLO(str(config.weights))

    @property
    def name(self) -> str: return "ultralytics-yolo-pose"

    def detect(self, image: Any) -> list[PoseCandidate]:
        result = self.model.predict(image, classes=[0], conf=self.config.confidence_threshold, iou=self.config.iou_threshold, imgsz=self.config.image_size, device=self.device, verbose=False)[0]
        boxes, points = getattr(result, "boxes", None), getattr(result, "keypoints", None)
        if boxes is None or points is None: return []
        coordinates, confidences = _as_list(points.xy), _as_list(points.conf)
        if len(confidences) < len(coordinates):
            confidences = [[0.0] * len(COCO_KEYPOINT_NAMES) for _ in coordinates]
        bboxes, scores = _as_list(boxes.xyxy), _as_list(boxes.conf)
        return [PoseCandidate(tuple(map(float, bbox)), float(score), tuple(ProviderKeypoint(COCO_KEYPOINT_NAMES[index], float(point[0]), float(point[1]), float(confidence[index]) if index < len(confidence) else 0.0) for index, point in enumerate(person[:17]) if len(point) >= 2)) for bbox, score, person, confidence in zip(bboxes, scores, coordinates, confidences) if len(bbox) == 4]


class MediaPipePoseDetector(PoseDetector):
    """Adapter MediaPipe task bundle, переводящий normalized landmarks в пиксели."""
    def __init__(self, config: PoseModelConfig, _device: str) -> None:
        _require_file(config.weights, "MediaPipe pose")
        if config.weights.suffix.lower() != ".task": raise ValueError("MediaPipe pose weights must use the .task format")
        try:
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError("Install the 'ml-mediapipe' extra for provider mediapipe") from error
        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(config.weights)), running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=config.mediapipe_num_poses, min_pose_detection_confidence=config.mediapipe_min_pose_detection_confidence, min_pose_presence_confidence=config.mediapipe_min_pose_presence_confidence, min_tracking_confidence=config.mediapipe_min_tracking_confidence)
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    @property
    def name(self) -> str: return "mediapipe-pose-landmarker"

    def detect(self, image: Any) -> list[PoseCandidate]:
        height, width = image.shape[:2]; result = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=image[:, :, ::-1].copy()))
        people = []
        for landmarks in result.pose_landmarks:
            points = tuple(ProviderKeypoint(MEDIAPIPE_KEYPOINT_NAMES[index], float(point.x) * width, float(point.y) * height, min(value for value in (point.visibility, point.presence) if value is not None) if point.visibility is not None or point.presence is not None else 1.0) for index, point in enumerate(landmarks[:33]))
            people.append(PoseCandidate(None, sum(point.confidence for point in points) / len(points) if points else 0.0, points))
        return people


class OnnxRtmposeDetector(PoseDetector):
    """Двухступенчатый ONNX pipeline: person detector -> crop -> RTMPose.

    Детектор сначала задаёт bbox человека, затем RTMPose работает только по crop.
    Координаты SimCC результата переводятся обратно в систему исходного JPEG.
    """
    def __init__(self, config: PoseModelConfig, _device: str) -> None:
        _require_file(config.onnx_detector_weights, "ONNX person detector"); _require_file(config.weights, "RTMPose")
        try:
            _prepare_onnx_cuda_runtime()
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install the 'ml-onnx' extra for provider onnx_rtmpose") from error
        self.config = config; self.detector = ort.InferenceSession(str(config.onnx_detector_weights), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]); self.pose = ort.InferenceSession(str(config.weights), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    @property
    def name(self) -> str: return "onnx-rtmpose"

    def detect(self, image: Any) -> list[PoseCandidate]:
        return [self._pose(image, person) for person in self._people(image)]

    def _people(self, image: Any) -> list[PersonCandidate]:
        """Выполнить provider-specific person preprocessing внутри ONNX pipeline."""
        import cv2
        import numpy as np
        height, width = image.shape[:2]; size = self.config.image_size; scale = min(size / width, size / height); resized = cv2.resize(image, (round(width * scale), round(height * scale)))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8); top, left = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2; canvas[top:top+resized.shape[0], left:left+resized.shape[1]] = resized
        if self.config.onnx_person_detector is OnnxPersonDetector.RTMDET:
            tensor = ((canvas.astype(np.float32) - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]).transpose(2, 0, 1)[None].astype(np.float32); output = self.detector.run(None, {self.detector.get_inputs()[0].name: tensor})[0][0]
            candidates = [PersonCandidate(((float(x1)-left)/scale, (float(y1)-top)/scale, (float(x2)-left)/scale, (float(y2)-top)/scale), float(score)) for x1,y1,x2,y2,score in output if float(score) >= self.config.confidence_threshold]
            return _non_maximum_suppression(candidates, self.config.iou_threshold)
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0; output = self.detector.run(None, {self.detector.get_inputs()[0].name: tensor})[0][0]
        return [PersonCandidate(((float(x1)-left)/scale, (float(y1)-top)/scale, (float(x2)-left)/scale, (float(y2)-top)/scale), float(score)) for x1,y1,x2,y2,score,cls in output if int(cls) == 0 and float(score) >= self.config.confidence_threshold]

    def _pose(self, image: Any, person: PersonCandidate) -> PoseCandidate:
        """Расширить bbox, выполнить RTMPose и вернуть keypoints исходного кадра."""
        import cv2
        import numpy as np
        height, width = image.shape[:2]; x1,y1,x2,y2 = person.bbox_xyxy; padx,pady=(x2-x1)*.125,(y2-y1)*.125; x1,y1,x2,y2=max(0,x1-padx),max(0,y1-pady),min(width,x2+padx),min(height,y2+pady)
        crop = image[round(y1):round(y2),round(x1):round(x2)]
        if crop.size == 0: return PoseCandidate(person.bbox_xyxy, person.confidence, ())
        pose_image = cv2.resize(crop, (192,256))[:, :, ::-1].astype(np.float32); pose_image = (pose_image - [123.675,116.28,103.53]) / [58.395,57.12,57.375]
        simcc_x, simcc_y = self.pose.run(None, {self.pose.get_inputs()[0].name: pose_image.transpose(2,0,1)[None].astype(np.float32)})
        points = tuple(ProviderKeypoint(COCO_KEYPOINT_NAMES[index], x1+(int(np.argmax(xs))/2)*(x2-x1)/192, y1+(int(np.argmax(ys))/2)*(y2-y1)/256, float(np.sqrt(float(np.max(xs))*float(np.max(ys))))) for index,(xs,ys) in enumerate(zip(simcc_x[0],simcc_y[0])))
        return PoseCandidate(person.bbox_xyxy, person.confidence, points)


def create_person_detector(config: PersonModelConfig, device: str) -> PersonDetector:
    """Создать person adapter по enum; неизвестный provider — ошибка старта worker."""
    providers = {PersonProvider.ULTRALYTICS: UltralyticsPersonDetector, PersonProvider.RTMDET: OnnxRtmdetPersonDetector, PersonProvider.DFINE: OnnxDFinePersonDetector, PersonProvider.RFDETR_LARGE: RFDetrLargePersonDetector}
    try: return providers[config.provider](config, device)
    except KeyError as error: raise ValueError(f"Unsupported person provider {config.provider!r}; use 'ultralytics', 'rtmdet', 'dfine' or 'rfdetr_large'") from error


def create_pose_detector(config: PoseModelConfig, device: str) -> PoseDetector:
    """Создать pose adapter по enum, сохраняя единый внешний контракт."""
    providers = {PoseProvider.ULTRALYTICS: UltralyticsPoseDetector, PoseProvider.MEDIAPIPE: MediaPipePoseDetector, PoseProvider.ONNX_RTMPOSE: OnnxRtmposeDetector}
    try: return providers[config.provider](config, device)
    except KeyError as error: raise ValueError(f"Unsupported pose provider {config.provider!r}; use 'ultralytics', 'mediapipe' or 'onnx_rtmpose'") from error


def _as_list(value: Any) -> list[Any]:
    """Привести tensor/ndarray output backend к обычному списку для обхода Python."""
    if hasattr(value, "cpu"): value = value.cpu()
    if hasattr(value, "tolist"): value = value.tolist()
    return value if isinstance(value, list) else []
