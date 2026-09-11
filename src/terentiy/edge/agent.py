from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from terentiy.common.config import AgentConfig
from terentiy.common.http_client import ApiError
from terentiy.edge.backend import BackendClient
from terentiy.edge.camera import CameraError, CameraSource
from terentiy.edge.media import (
    JpegEncoder,
    MlDiagnosticImageWriter,
    MotionDiagnosticImageWriter,
    MotionJpegEncoder,
    PoseDiagnosticImageWriter,
    PoseJpegEncoder,
)
from terentiy.edge.ml import FrameInput, MlAdapter, PersonDetectionResult
from terentiy.edge.motion import MotionDetectionResult, MotionDetector
from terentiy.edge.pose import PoseAdapter, PoseDetectionResult
from terentiy.edge.state import AgentIdentity, AgentStateStore


LOGGER = logging.getLogger(__name__)


def now_iso() -> str:
    """Вернуть текущее время UTC в формате ISO 8601 для API."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class ImagePipeline:
    """Зависимости обработки кадра: ML, motion, JPEG и диагностические файлы."""

    ml: MlAdapter
    encoder: JpegEncoder
    motion_detector: MotionDetector | None = None
    motion_encoder: MotionJpegEncoder | None = None
    diagnostic_writer: MlDiagnosticImageWriter | None = None
    motion_diagnostic_writer: MotionDiagnosticImageWriter | None = None
    # Pose-зависимости отдельны от старого person/motion pipeline.
    pose: PoseAdapter | None = None
    pose_encoder: PoseJpegEncoder | None = None
    pose_diagnostic_writer: PoseDiagnosticImageWriter | None = None

    def __post_init__(self) -> None:
        """Создать используемый по умолчанию motion-кодировщик."""
        if self.motion_encoder is None:
            self.motion_encoder = MotionJpegEncoder()
        # Кодировщик создаём только для подключённого pose-контура.
        if self.pose is not None and self.pose_encoder is None:
            self.pose_encoder = PoseJpegEncoder()


class EdgeAgent:
    """Координирует камеру, регистрацию, ML-слой и связь с backend."""

    def __init__(
        self, config: AgentConfig, backend: BackendClient, camera: CameraSource,
        state_store: AgentStateStore, image_pipeline: ImagePipeline,
    ) -> None:
        """Внедрить инфраструктуру, pipeline обработки кадра и сохранённую идентичность."""
        self.config = config
        self.backend = backend
        self.camera = camera
        self.state_store = state_store
        self.image_pipeline = image_pipeline
        self.identity = state_store.load()
        self.camera_connected = False
        self.stream_active = False
        self.last_frame_at: str | None = None
        self._last_image_publish = 0.0
        self._last_heartbeat = 0.0
        # Отдельное монотонное время исключает влияние смены системных часов на интервал 0,5 с.
        self._last_pose_detection = 0.0

    def ensure_registration(self) -> None:
        """Активировать агент заранее прошитым кодом его установки."""
        if self.identity.registered:
            LOGGER.info("Saved identity loaded | agent_id=%s | activation not required", self.identity.agent_id)
            return
        LOGGER.info("Agent is not activated; starting activation")
        while not self.identity.registered:
            try:
                result = self.backend.activate(
                    self.config.agent_name, self.config.camera_id,
                    self.config.software_version, self.config.installation_code,
                )
            except ApiError as error:
                LOGGER.warning("Backend registration unavailable [%s]: %s", error.code, error)
                time.sleep(self.config.registration_poll_seconds)
                continue
            self.identity = AgentIdentity(agent_id=result["agent_id"], device_token=result["device_token"])
            self.state_store.save(self.identity)
            LOGGER.info("Agent activated | agent_id=%s | identity saved", self.identity.agent_id)
            return

    def connect_camera(self) -> None:
        """Открыть RTSP-поток и проверить получение первого кадра."""
        LOGGER.info("Opening RTSP camera | camera_id=%s", self.config.camera_id)
        if self.image_pipeline.motion_detector is not None:
            self.image_pipeline.motion_detector.reset()
        self.camera.connect()
        self.camera_connected = True
        received, _frame = self.camera.read()
        self.stream_active = received
        if not received:
            self.camera.close()
            self.camera_connected = False
            raise CameraError("RTSP stream opened but the first frame was not decoded")
        self.last_frame_at = now_iso()
        frame_shape = getattr(_frame, "shape", None)
        LOGGER.info("RTSP camera ready | camera_id=%s | first_frame_shape=%s", self.config.camera_id, frame_shape)

    def status_payload(self) -> dict[str, object]:
        """Сформировать контракт текущего технического состояния агента."""
        return {
            "reported_at": now_iso(), "agent_online": True,
            "camera_connected": self.camera_connected, "stream_active": self.stream_active,
            "ml_ready": self.image_pipeline.ml.ready, "queue_size": 0,
            "software_version": self.config.software_version,
            "model_version": self.image_pipeline.ml.model_version, "last_frame_at": self.last_frame_at,
        }

    def heartbeat(self) -> None:
        """Отправить один авторизованный heartbeat на backend."""
        if not self.identity.registered:
            raise RuntimeError("Agent is not registered")
        payload = self.status_payload()
        self.backend.report_status(
            self.identity.agent_id or "", self.identity.device_token or "", payload
        )
        LOGGER.info(
            "Heartbeat accepted | camera_connected=%s | stream_active=%s | ml_ready=%s | last_frame=%s",
            payload["camera_connected"], payload["stream_active"], payload["ml_ready"],
            payload["last_frame_at"],
        )

    def detect_people(self, frame: object, captured_at: datetime) -> PersonDetectionResult | None:
        """Выполнить ML-детекцию людей либо сообщить, почему она недоступна."""
        if not self.image_pipeline.ml.ready:
            LOGGER.error("ML is not ready; the current image was not uploaded")
            return None
        result = self.image_pipeline.ml.detect(FrameInput(
            camera_id=self.config.camera_id, captured_at=captured_at, image=frame
        ))
        if not result.success:
            LOGGER.error("ML inference failed [%s]; image was not uploaded", result.error_code)
            return None
        return result

    def detect_motion(self, frame: object) -> MotionDetectionResult:
        """Выполнить motion-детекцию либо вернуть нейтральный результат без детектора."""
        if self.image_pipeline.motion_detector is None:
            return MotionDetectionResult(success=True, background_ready=False, motion_present=False)
        return self.image_pipeline.motion_detector.detect(frame)

    def detect_pose(self, frame: object, captured_at: datetime) -> PoseDetectionResult | None:
        """Выполнить независимый pose-инференс или вернуть ``None``, если он недоступен."""
        # Person detection не используется здесь намеренно: это отдельная модель и контракт.
        if self.image_pipeline.pose is None or not self.image_pipeline.pose.ready:
            LOGGER.warning("Pose model is not ready; pose detection skipped")
            return None
        result = self.image_pipeline.pose.detect(FrameInput(
            camera_id=self.config.camera_id, captured_at=captured_at, image=frame,
        ))
        if not result.success:
            LOGGER.error("Pose inference failed [%s]", result.error_code)
            return None
        return result

    @staticmethod
    def _format_pose_keypoints(result: PoseDetectionResult) -> str:
        """Собрать читаемую однострочную запись всех координат для production-лога."""
        # Формат включает имя, координаты и confidence, чтобы лог был самодостаточным.
        return "; ".join(
            "P{}[{}]".format(
                person_index,
                ", ".join(
                    f"{point.name}=({point.x:.1f},{point.y:.1f};{point.confidence:.2f})"
                    for point in person.keypoints
                ),
            )
            for person_index, person in enumerate(result.people, start=1)
        ) or "no people"

    def save_pose_diagnostic(
        self, frame: object, captured_at: datetime, result: PoseDetectionResult,
    ) -> str | None:
        """Сохранить pose-JPEG при включённой диагностике и вернуть имя файла для лога."""
        writer = self.image_pipeline.pose_diagnostic_writer
        encoder = self.image_pipeline.pose_encoder
        # Выключенная диагностика не создаёт ни каталога, ни JPEG, ни побочных файлов.
        if writer is None or encoder is None:
            return None
        try:
            # Рисуем точки только перед локальным сохранением, не посылая JPEG на сервер.
            jpeg = encoder.encode(frame, result)
            path = writer.save(jpeg, captured_at, result)
            # В логе нужно имя, а не абсолютный путь, как требует план шага.
            return path.name
        except (OSError, RuntimeError) as error:
            LOGGER.exception("Pose diagnostic image save failed | error=%s", error)
            return None

    def run_pose_detection(self, frame: object, captured_at: datetime) -> None:
        """Распознать позу, опционально сохранить JPEG и записать связанный результат в лог."""
        result = self.detect_pose(frame, captured_at)
        # Ошибки уже залогированы ``detect_pose``; успешный пустой кадр не является ошибкой.
        if result is None:
            return
        diagnostic_name = self.save_pose_diagnostic(frame, captured_at, result)
        LOGGER.info(
            "Pose detection complete | people=%s | keypoints=%s | diagnostic_image=%s",
            len(result.people), self._format_pose_keypoints(result), diagnostic_name or "none",
        )

    def is_pose_due(self, monotonic_now: float) -> bool:
        """Проверить расписание pose без чтения камеры и без зависимости от системных часов."""
        # Отдельная проверка делает правило 0,5 с прозрачным и unit-testable.
        return (
            self.image_pipeline.pose is not None
            and monotonic_now - self._last_pose_detection >= self.config.pose.sample_interval_seconds
        )

    def encode_person_image(self, frame: object, detection: PersonDetectionResult) -> bytes:
        """Закодировать кадр с разметкой результатов детекции людей в JPEG."""
        return self.image_pipeline.encoder.encode(frame, detection)

    def encode_motion_image(self, frame: object, motion: MotionDetectionResult) -> bytes:
        """Закодировать кадр с разметкой результатов motion-детекции в JPEG."""
        return self.image_pipeline.motion_encoder.encode(frame, motion)

    def save_person_diagnostic(
        self, jpeg: bytes, captured_at: datetime, detection: PersonDetectionResult,
    ) -> None:
        """Сохранить JPEG детекции людей, если diagnostic writer включён."""
        if self.image_pipeline.diagnostic_writer is not None:
            try:
                diagnostic_path = self.image_pipeline.diagnostic_writer.save(
                    jpeg, captured_at, detection
                )
                LOGGER.info(
                    "ML diagnostic image saved | path=%s | people=%s | present=%s",
                    diagnostic_path, detection.person_count, detection.person_present,
                )
            except OSError as error:
                LOGGER.exception("ML diagnostic image save failed | error=%s", error)

    def save_motion_diagnostic(
        self, jpeg: bytes, captured_at: datetime, motion: MotionDetectionResult,
    ) -> None:
        """Сохранить JPEG motion-детекции, если diagnostic writer включён."""
        if self.image_pipeline.motion_diagnostic_writer is not None:
            try:
                motion_path = self.image_pipeline.motion_diagnostic_writer.save(
                    jpeg, captured_at, motion
                )
                LOGGER.info(
                    "Motion diagnostic image saved | path=%s | motion=%s | regions=%s",
                    motion_path, motion.motion_present, len(motion.regions),
                )
            except OSError as error:
                LOGGER.exception("Motion diagnostic image save failed | error=%s", error)

    def publish_image(self, payload: dict[str, object]) -> bool:
        """Отправить подготовленный контракт latest-image на backend."""
        if not self.identity.registered:
            raise RuntimeError("Agent is not registered")
        try:
            self.backend.upload_latest_image(
                self.identity.agent_id or "", self.identity.device_token or "", payload
            )
        except ApiError as error:
            LOGGER.warning("Image publishing failed [%s]: %s", error.code, error)
            return False
        return True

    @staticmethod
    def build_image_payload(
        captured_at: datetime, detection: PersonDetectionResult, motion: MotionDetectionResult,
        jpeg: bytes, motion_jpeg: bytes,
    ) -> dict[str, object]:
        """Преобразовать результаты анализа и JPEG в контракт endpoint latest-image."""
        confidences = [item.confidence for item in detection.detections]
        return {
            "captured_at": captured_at.isoformat().replace("+00:00", "Z"),
            "model_name": detection.model_name,
            "model_version": detection.model_version,
            "detection": {
                "person_present": detection.person_present,
                "person_count": detection.person_count,
                "max_confidence": max(confidences, default=0.0),
                "inference_time_ms": detection.inference_time_ms,
            },
            "content_base64": base64.b64encode(jpeg).decode("ascii"),
            "motion": {
                "success": motion.success,
                "background_ready": motion.background_ready,
                "motion_present": motion.motion_present,
                "region_count": len(motion.regions),
                "changed_area_ratio": motion.changed_area_ratio,
                "processing_time_ms": motion.processing_time_ms,
                "error_code": motion.error_code,
            },
            "motion_content_base64": base64.b64encode(motion_jpeg).decode("ascii"),
        }

    def _ensure_camera_connection(self) -> None:
        """Подключить камеру, только если активного соединения ещё нет."""
        if self.camera_connected:
            return
        try:
            self.connect_camera()
            LOGGER.info("Camera connected")
        except Exception as error:
            LOGGER.warning("Camera connection failed: %s", error)

    def read_camera_frame(self) -> object | None:
        """Прочитать следующий кадр камеры либо отметить разрыв потока."""
        if not self.camera_connected:
            return None
        received, frame = self.camera.read()
        self.stream_active = received
        if not received:
            LOGGER.warning("Camera stream interrupted; reconnecting")
            self.camera.close()
            self.camera_connected = False
            return None
        self.last_frame_at = now_iso()
        return frame

    def send_heartbeat(self) -> None:
        """Отправить heartbeat и записать ошибку недоступности backend."""
        try:
            self.heartbeat()
        except ApiError as error:
            LOGGER.warning("Backend heartbeat failed [%s]: %s", error.code, error)

    def _wait_for_next_cycle(self) -> None:
        """Выдержать интервал опроса камеры перед следующей итерацией цикла."""
        # Без pose сохраняем старую частоту цикла; с pose кадр проверяется не реже 0,5 с.
        interval = self.config.motion.sample_interval_seconds
        if self.image_pipeline.pose is not None:
            interval = min(interval, self.config.pose.sample_interval_seconds)
        time.sleep(interval)

    def run(self) -> None:
        """Запустить регистрацию, чтение камеры, heartbeat и переподключение."""
        self._ensure_camera_connection()
        self.ensure_registration()
        try:
            while True:
                self._ensure_camera_connection()
                frame = self.read_camera_frame()
                monotonic_now = time.monotonic()
                # Pose живёт вне ветки публикации изображения и поэтому не зависит от backend.
                if frame is not None and self.is_pose_due(monotonic_now):
                    self.run_pose_detection(frame, datetime.now(timezone.utc))
                    # Обновляем время даже при ошибке, чтобы не устроить цикл повторных ошибок.
                    self._last_pose_detection = monotonic_now
                if frame is not None and (
                    monotonic_now - self._last_image_publish
                    >= self.config.image_publish_interval_seconds
                ):
                    captured_at = datetime.now(timezone.utc)
                    motion = self.detect_motion(frame)
                    detection = self.detect_people(frame, captured_at)
                    if detection is not None:
                        person_jpeg = self.encode_person_image(frame, detection)
                        motion_jpeg = self.encode_motion_image(frame, motion)
                        self.save_person_diagnostic(person_jpeg, captured_at, detection)
                        self.save_motion_diagnostic(motion_jpeg, captured_at, motion)
                        payload = self.build_image_payload(
                            captured_at, detection, motion, person_jpeg, motion_jpeg
                        )
                        if self.publish_image(payload):
                            LOGGER.info(
                                "Analysis images uploaded | yolo_bytes=%s | motion_bytes=%s | people=%s | motion=%s",
                                len(person_jpeg), len(motion_jpeg), detection.person_count,
                                motion.motion_present,
                            )
                    self._last_image_publish = monotonic_now
                if monotonic_now - self._last_heartbeat >= self.config.heartbeat_interval_seconds:
                    self.send_heartbeat()
                    self._last_heartbeat = monotonic_now
                self._wait_for_next_cycle()
        finally:
            self.camera.close()
            LOGGER.info("Agent stopped; RTSP camera closed")
