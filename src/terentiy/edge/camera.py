from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import threading
import time
from typing import Any

from terentiy.common.config import CameraConfig


LOGGER = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Ошибка подключения к камере или получения RTSP-потока."""


class CameraSource(ABC):
    """Интерфейс источника кадров, используемый основным циклом агента."""

    @abstractmethod
    def connect(self) -> None:
        """Открыть соединение с камерой и подготовить декодирование кадров."""

    @abstractmethod
    def read(self) -> tuple[bool, Any | None]:
        """Получить следующий кадр и признак успешного декодирования."""

    @abstractmethod
    def close(self) -> None:
        """Освободить соединение и связанные с декодером ресурсы."""


class OpenCvRtspCamera(CameraSource):
    """Постоянно читает RTSP и предоставляет только самый свежий кадр."""

    def __init__(self, config: CameraConfig) -> None:
        """Сохранить настройки камеры; соединение открывается методом connect."""
        self._config = config
        self._capture: Any | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._first_frame_event = threading.Event()
        self._state_lock = threading.RLock()
        self._latest_frame: Any | None = None
        self._latest_frame_monotonic: float | None = None
        self._latest_sequence = 0
        self._reader_running = False

    def connect(self) -> None:
        """Открыть RTSP и запустить непрерывное вычитывание кадров в фоне."""
        if not self._config.rtsp_url:
            raise CameraError("RTSP URL is empty")
        self.close()
        try:
            import cv2
        except ImportError as error:
            raise CameraError("OpenCV is required: install terentiy[camera]") from error
        # Open/read timeouts относятся к параметрам открытия FFmpeg-потока:
        # установка через capture.set() после открытия для них уже слишком поздняя.
        parameters: list[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            parameters.extend((cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._config.open_timeout_ms))
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            parameters.extend((cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._config.read_timeout_ms))
        capture = cv2.VideoCapture(self._config.rtsp_url, cv2.CAP_FFMPEG, parameters)
        if not capture.isOpened():
            capture.release()
            raise CameraError("Unable to open RTSP stream")

        with self._state_lock:
            self._capture = capture
            self._latest_frame = None
            self._latest_frame_monotonic = None
            self._latest_sequence = 0
            self._reader_running = True
            self._stop_event.clear()
            self._first_frame_event.clear()

        self._reader_thread = threading.Thread(
            target=self._read_continuously,
            name="terentiy-rtsp-reader",
            daemon=True,
        )
        self._reader_thread.start()

        # connect() считается успешным только после реального декодирования.
        timeout_seconds = max(self._config.read_timeout_ms / 1000, 0.1)
        self._first_frame_event.wait(timeout_seconds)
        with self._state_lock:
            first_frame_received = self._latest_frame is not None and self._reader_running
        if not first_frame_received:
            self.close()
            raise CameraError("RTSP stream opened but the first frame was not decoded")
        LOGGER.info("RTSP background reader started")

    def read(self) -> tuple[bool, Any | None]:
        """Вернуть копию последнего свежего кадра, не читая очередь RTSP."""
        with self._state_lock:
            if (
                not self._reader_running
                or self._latest_frame is None
                or self._latest_frame_monotonic is None
            ):
                return False, None
            age_seconds = time.monotonic() - self._latest_frame_monotonic
            maximum_age_seconds = max(self._config.read_timeout_ms / 1000, 0.1)
            if age_seconds > maximum_age_seconds:
                LOGGER.warning("Latest RTSP frame is stale | age_seconds=%.2f", age_seconds)
                return False, None
            frame = self._latest_frame.copy()
            sequence = self._latest_sequence
        LOGGER.info(
            "Latest RTSP frame selected | sequence=%s | age_ms=%.1f",
            sequence, age_seconds * 1000,
        )
        return True, frame

    def close(self) -> None:
        """Остановить reader, освободить FFmpeg и удалить сохранённый кадр."""
        self._stop_event.set()
        with self._state_lock:
            capture = self._capture
            reader_thread = self._reader_thread
        if capture is not None:
            # release помогает разблокировать capture.read при остановке.
            capture.release()
        if reader_thread is not None and reader_thread is not threading.current_thread():
            reader_thread.join(timeout=max(self._config.read_timeout_ms / 1000, 0.1) + 0.5)
        with self._state_lock:
            self._capture = None
            self._reader_thread = None
            self._latest_frame = None
            self._latest_frame_monotonic = None
            self._reader_running = False

    def _read_continuously(self) -> None:
        """Непрерывно опустошать FFmpeg-очередь, заменяя предыдущий кадр новым."""
        failure_detected = False
        try:
            while not self._stop_event.is_set():
                with self._state_lock:
                    capture = self._capture
                if capture is None:
                    break
                received, frame = capture.read()
                if not received or frame is None:
                    failure_detected = not self._stop_event.is_set()
                    break
                with self._state_lock:
                    self._latest_frame = frame
                    self._latest_frame_monotonic = time.monotonic()
                    self._latest_sequence += 1
                self._first_frame_event.set()
        except Exception:
            failure_detected = not self._stop_event.is_set()
            LOGGER.exception("RTSP background reader failed")
        finally:
            with self._state_lock:
                self._reader_running = False
                frames_read = self._latest_sequence
            self._first_frame_event.set()
            if failure_detected:
                LOGGER.warning("RTSP background reader stopped because frame decoding failed")
            else:
                LOGGER.info("RTSP background reader stopped | frames_read=%s", frames_read)
