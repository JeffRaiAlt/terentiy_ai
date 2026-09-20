from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from terentiy.common.config import AgentConfig
from terentiy.common.http_client import ApiError
from terentiy.edge.backend import BackendClient
from terentiy.edge.frame_source import (
    FrameReadResult,
    FrameReadStatus,
    FrameSource,
    RecoverableFrameSourceError,
)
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
from terentiy.edge.tracking import PoseObservation, PoseTrackingComponents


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
    """Координирует источник кадров, регистрацию, ML-слой и связь с backend."""

    def __init__(
        self, config: AgentConfig, backend: BackendClient, frame_source: FrameSource,
        state_store: AgentStateStore, image_pipeline: ImagePipeline,
        pose_tracking: PoseTrackingComponents | None = None,
    ) -> None:
        """Внедрить инфраструктуру, pipeline обработки кадра и сохранённую идентичность."""
        self.config = config
        self.backend = backend
        self.frame_source = frame_source
        self.state_store = state_store
        self.image_pipeline = image_pipeline
        self.pose_tracking = pose_tracking
        self.identity = state_store.load()
        self.source_connected = False
        self.stream_active = False
        self.last_frame_at: str | None = None
        self._last_image_publish = 0.0
        self._last_heartbeat = 0.0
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

    def connect_source(self) -> None:
        """Открыть настроенный источник, не потребляя его первый кадр."""
        LOGGER.info(
            "Opening frame source | type=%s | camera_id=%s",
            self.config.frame_source.type, self.config.camera_id,
        )
        self.frame_source.connect()
        self.source_connected = True
        self.stream_active = False
        LOGGER.info("Frame source connected | type=%s", self.config.frame_source.type)

    def status_payload(self) -> dict[str, object]:
        """Сформировать контракт текущего технического состояния агента."""
        return {
            "reported_at": now_iso(), "agent_online": True,
            # Имя поля сохраняется ради совместимости существующего backend API.
            "camera_connected": self.source_connected, "stream_active": self.stream_active,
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
            "T{}[{}]".format(
                person.track_id if person.track_id is not None else f"?/{person_index}",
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

    def reset_pose_tracking(self) -> None:
        """Сбросить ID и анализ истории, когда кадры больше не принадлежат одному потоку."""
        if self.image_pipeline.pose is not None:
            self.image_pipeline.pose.reset_tracking()
        if self.pose_tracking is not None:
            previous_session_id = self.pose_tracking.observations.start_new_session()
            self.pose_tracking.repository.clear_session(previous_session_id)

    def is_pose_due(self, monotonic_now: float) -> bool:
        """Проверить расписание pose без чтения камеры и без зависимости от системных часов."""
        # Отдельная проверка сохраняет расписание pose явным и удобным для unit-тестов.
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

    def _ensure_source_connection(self) -> None:
        """Подключить источник, только если он ещё не открыт."""
        if self.source_connected:
            return
        try:
            self.connect_source()
        except RecoverableFrameSourceError as error:
            LOGGER.warning("Frame source connection failed: %s", error)

    def read_frame(self) -> FrameReadResult:
        """Прочитать общий источник и обработать только его транспортное состояние."""
        if not self.source_connected:
            return FrameReadResult.temporary_unavailable()
        result = self.frame_source.read()
        self.stream_active = result.status is FrameReadStatus.FRAME
        if result.status is FrameReadStatus.TEMPORARY_UNAVAILABLE:
            LOGGER.warning("Frame source interrupted; reconnecting")
            self.reset_pose_tracking()
            self.frame_source.close()
            self.source_connected = False
            return result
        if result.status is FrameReadStatus.EXHAUSTED:
            self.source_connected = False
            return result
        if result.discontinuity:
            if self.image_pipeline.motion_detector is not None:
                self.image_pipeline.motion_detector.reset()
            self.reset_pose_tracking()
        self.last_frame_at = now_iso()
        return result

    def send_heartbeat(self) -> None:
        """Отправить heartbeat и записать ошибку недоступности backend."""
        try:
            self.heartbeat()
        except ApiError as error:
            LOGGER.warning("Backend heartbeat failed [%s]: %s", error.code, error)

    def _wait_for_next_cycle(self) -> None:
        """Выдержать интервал опроса камеры перед следующей итерацией цикла."""
        # После долгого inference не добавляем ещё одну полную паузу сверх pose-интервала.
        interval = self.config.motion.sample_interval_seconds
        if self.image_pipeline.pose is not None:
            remaining_pose_delay = max(
                0.0, self.config.pose.sample_interval_seconds - (time.monotonic() - self._last_pose_detection)
            )
            interval = min(interval, remaining_pose_delay)
        time.sleep(interval)

    def create_pose_observations(
        self, frame: object, captured_at: datetime, result: PoseDetectionResult,
    ) -> list[PoseObservation]:
        """Построить observation на каждого человека; пустой список означает отключённый tracking."""
        if self.pose_tracking is None:
            return []
        return self.pose_tracking.observations.create(captured_at, frame, result)

    def analyze_pose_observation(self, observation: PoseObservation) -> PoseObservation:
        """Применить analyzer к observation, который сам получает историю нужного track_id."""
        if self.pose_tracking is None:
            raise RuntimeError("Pose tracking must be configured before observation analysis")
        return replace(observation, analysis=self.pose_tracking.analyzer.analyze(observation))

    def persist_pose_observation(self, observation: PoseObservation) -> None:
        """Добавить observation в историю и append-only JSONL, не прерывая camera loop при ошибке диска."""
        if self.pose_tracking is None:
            raise RuntimeError("Pose tracking must be configured before observation persistence")
        self.pose_tracking.repository.append(observation)
        try:
            self.pose_tracking.sink.append(observation)
        except OSError as error:
            LOGGER.exception("Pose tracking observation save failed | error=%s", error)

    def log_pose_detection(
        self, result: PoseDetectionResult, observations: list[PoseObservation], diagnostic_name: str | None,
    ) -> None:
        """Записать одну итоговую строку pose-кадра после всех его побочных операций."""
        LOGGER.info(
            "Pose detection complete | raw_people=%s | people=%s | tracks=%s | inference_ms=%.1f | "
            "keypoints=%s | diagnostic_image=%s",
            result.raw_people_count, len(result.people), [item.track_id for item in observations],
            result.inference_time_ms, self._format_pose_keypoints(result), diagnostic_name or "none",
        )

    def warn_if_pose_inference_is_slow(self, result: PoseDetectionResult) -> None:
        """Предупредить, когда один pose inference уже дольше заданной частоты pose-кадров."""
        interval_ms = self.config.pose.sample_interval_seconds * 1000
        if result.inference_time_ms > interval_ms:
            LOGGER.warning(
                "Pose inference exceeds configured interval | inference_ms=%.1f | interval_ms=%.1f | "
                "effect=some source frames will be skipped",
                result.inference_time_ms, interval_ms,
            )

    def process_due_pose(self, frame: object | None, monotonic_now: float) -> None:
        """Обработать позу, если пришёл кадр и подошло время следующей проверки."""
        if frame is None or not self.is_pose_due(monotonic_now):
            return
        captured_at = datetime.now(timezone.utc)
        pose_result = self.detect_pose(frame, captured_at)
        self._last_pose_detection = monotonic_now
        if pose_result is None:
            return
        self.warn_if_pose_inference_is_slow(pose_result)
        observations = self.create_pose_observations(frame, captured_at, pose_result)
        # Сейчас именно здесь идет детекция падения
        for observation in observations:
            analyzed_observation = self.analyze_pose_observation(observation)
            self.persist_pose_observation(analyzed_observation)
        diagnostic_name = self.save_pose_diagnostic(frame, captured_at, pose_result)
        self.log_pose_detection(pose_result, observations, diagnostic_name)

    def process_due_image_publish(self, frame: object | None, monotonic_now: float) -> None:
        """Проанализировать и опубликовать кадр только при наступлении интервала backend-публикации."""
        if frame is None or monotonic_now - self._last_image_publish < self.config.image_publish_interval_seconds:
            return
        captured_at = datetime.now(timezone.utc)
        motion = self.detect_motion(frame)
        detection = self.detect_people(frame, captured_at)
        self._last_image_publish = monotonic_now
        if detection is None:
            return
        person_jpeg = self.encode_person_image(frame, detection)
        motion_jpeg = self.encode_motion_image(frame, motion)
        self.save_person_diagnostic(person_jpeg, captured_at, detection)
        self.save_motion_diagnostic(motion_jpeg, captured_at, motion)
        payload = self.build_image_payload(captured_at, detection, motion, person_jpeg, motion_jpeg)
        if self.publish_image(payload):
            LOGGER.info(
                "Analysis images uploaded | yolo_bytes=%s | motion_bytes=%s | people=%s | motion=%s",
                len(person_jpeg), len(motion_jpeg), detection.person_count, motion.motion_present,
            )

    def process_due_heartbeat(self, monotonic_now: float) -> None:
        """Отправить heartbeat при наступлении его независимого расписания."""
        if monotonic_now - self._last_heartbeat < self.config.heartbeat_interval_seconds:
            return
        self.send_heartbeat()
        self._last_heartbeat = monotonic_now

    @staticmethod
    def frame_from_read_result(read_result: FrameReadResult) -> object | None:
        """Извлечь кадр только из успешного transport-результата."""
        return read_result.frame if read_result.status is FrameReadStatus.FRAME else None

    def run(self) -> None:
        """Запустить регистрацию, чтение источника, heartbeat и переподключение."""
        try:
            self._ensure_source_connection()
            self.ensure_registration()
            while True:
                self._ensure_source_connection()
                read_result = self.read_frame()
                if read_result.status is FrameReadStatus.EXHAUSTED:
                    LOGGER.info("Frame source exhausted; agent run completed")
                    break
                frame = self.frame_from_read_result(read_result)
                monotonic_now = time.monotonic()
                self.process_due_pose(frame, monotonic_now)
                self.process_due_image_publish(frame, monotonic_now)
                self.process_due_heartbeat(monotonic_now)
                self._wait_for_next_cycle()
        finally:
            self.frame_source.close()
            self.source_connected = False
            self.stream_active = False
            LOGGER.info("Agent stopped; frame source closed")
