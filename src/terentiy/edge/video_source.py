from __future__ import annotations

import logging
import math
from pathlib import Path
import time
from typing import Any, Callable

from terentiy.common.config import VideoDirectoryConfig
from terentiy.edge.frame_source import FrameReadResult, FrameSource, FrameSourceError


LOGGER = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = frozenset(
    {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
)


class OpenCvVideoDirectorySource(FrameSource):
    """Последовательно эмулирует камеру кадрами из каталога видеофрагментов."""

    def __init__(
        self,
        config: VideoDirectoryConfig,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Сохранить каталог и часы; файлы фиксируются методом connect."""
        self._config = config
        self._monotonic_clock = monotonic_clock
        self._cv2: Any | None = None
        self._files: list[Path] = []
        self._file_index = -1
        self._capture: Any | None = None
        self._current_path: Path | None = None
        self._fps: float | None = None
        self._target_seconds = 0.0
        self._current_frame_index = -1
        self._last_read_monotonic: float | None = None
        self._first_frame_pending = False
        self._timing_warning_emitted = False
        self._frames_read_in_file = 0
        self._exhausted = False

    def connect(self) -> None:
        """Зафиксировать упорядоченный набор фрагментов и открыть первый файл."""
        self.close()
        directory = self._config.path
        if not directory or not directory.exists():
            raise FrameSourceError(f"Video directory does not exist: {directory}")
        if not directory.is_dir():
            raise FrameSourceError(f"Video source path is not a directory: {directory}")
        self._files = sorted(
            (
                path for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        if not self._files:
            raise FrameSourceError(
                f"Video directory contains no supported fragments: {directory}"
            )
        try:
            import cv2
        except ImportError as error:
            raise FrameSourceError("OpenCV is required to decode video fragments") from error
        self._cv2 = cv2
        self._file_index = -1
        self._exhausted = False
        self._last_read_monotonic = None
        if not self._open_next_file():
            raise FrameSourceError(f"Video directory contains no readable fragments: {directory}")
        LOGGER.info(
            "Video directory source ready | directory=%s | fragments=%s",
            directory, len(self._files),
        )

    def read(self) -> FrameReadResult:
        """Вернуть кадр в позиции, соответствующей времени с прошлого запроса."""
        if self._exhausted:
            return FrameReadResult.exhausted()
        if self._capture is None:
            raise FrameSourceError("Video directory source is not connected")

        now = self._monotonic_clock()
        while self._capture is not None:
            if self._first_frame_pending:
                result = self._read_first_frame(now)
            else:
                previous_read = self._last_read_monotonic
                elapsed = max(now - previous_read, 0.0) if previous_read is not None else 0.0
                result = self._read_at_elapsed_position(elapsed, now)
            if result is not None:
                return result
            if not self._open_next_file():
                self._exhausted = True
                LOGGER.info("Video directory source exhausted | fragments=%s", len(self._files))
                return FrameReadResult.exhausted()
        self._exhausted = True
        return FrameReadResult.exhausted()

    def close(self) -> None:
        """Закрыть текущий файл и очистить состояние декодера."""
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._current_path = None
        self._cv2 = None
        self._files = []
        self._file_index = -1
        self._fps = None
        self._last_read_monotonic = None
        self._first_frame_pending = False
        self._frames_read_in_file = 0

    def _open_next_file(self) -> bool:
        """Открыть следующий фрагмент, не считывая его первый кадр."""
        if self._capture is not None:
            LOGGER.info(
                "Video fragment completed | file=%s | sampled_frames=%s",
                self._current_path, self._frames_read_in_file,
            )
            self._capture.release()
            self._capture = None
        self._file_index += 1
        if self._file_index >= len(self._files):
            self._current_path = None
            return False
        path = self._files[self._file_index]
        capture = self._cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise FrameSourceError(f"Unable to open video fragment: {path}")
        raw_fps = float(capture.get(self._cv2.CAP_PROP_FPS))
        self._fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else None
        self._capture = capture
        self._current_path = path
        self._target_seconds = 0.0
        self._current_frame_index = -1
        self._first_frame_pending = True
        self._timing_warning_emitted = False
        self._frames_read_in_file = 0
        LOGGER.info("Video fragment opened | file=%s | fps=%s", path, self._fps or "unknown")
        return True

    def _read_first_frame(self, now: float) -> FrameReadResult | None:
        """Вернуть нулевой кадр фрагмента либо сообщить о повреждённом файле."""
        received, frame = self._capture.read()
        if not received or frame is None:
            raise FrameSourceError(f"Video fragment has no decodable frames: {self._current_path}")
        self._first_frame_pending = False
        self._current_frame_index = 0
        self._last_read_monotonic = now
        self._frames_read_in_file = 1
        return FrameReadResult.available(frame, discontinuity=True)

    def _read_at_elapsed_position(
        self, elapsed_seconds: float, now: float,
    ) -> FrameReadResult | None:
        """Сместиться по времени запроса и вернуть ближайший доступный кадр."""
        self._last_read_monotonic = now
        if self._fps is None:
            self._warn_timing_fallback(elapsed_seconds, None)
            received, frame = self._capture.read()
            if not received or frame is None:
                return None
            self._current_frame_index += 1
            self._frames_read_in_file += 1
            return FrameReadResult.available(frame)

        frame_period = 1.0 / self._fps
        self._target_seconds += elapsed_seconds
        # Камера в момент запроса отдаёт последний уже появившийся кадр, поэтому
        # выбираем frame не позднее целевого времени, а не будущий соседний frame.
        target_frame_index = int(math.floor(self._target_seconds * self._fps + 1e-9))
        if target_frame_index <= self._current_frame_index:
            target_frame_index = self._current_frame_index + 1
            self._warn_timing_fallback(elapsed_seconds, frame_period)
        selected_seconds = target_frame_index / self._fps
        if abs(selected_seconds - self._target_seconds) > 1e-6:
            self._warn_timing_fallback(elapsed_seconds, frame_period)

        if target_frame_index != self._current_frame_index + 1:
            seek_supported = bool(
                self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, target_frame_index)
            )
            if not seek_supported:
                self._warn_timing_fallback(elapsed_seconds, frame_period)
                return self._read_sequentially_to(target_frame_index)
        received, frame = self._capture.read()
        if not received or frame is None:
            return None
        self._current_frame_index = target_frame_index
        self._frames_read_in_file += 1
        return FrameReadResult.available(frame)

    def _read_sequentially_to(self, target_frame_index: int) -> FrameReadResult | None:
        """Дойти до требуемого кадра без seek, если backend его не поддерживает."""
        frame = None
        while self._current_frame_index < target_frame_index:
            received, frame = self._capture.read()
            if not received or frame is None:
                return None
            self._current_frame_index += 1
        self._frames_read_in_file += 1
        return FrameReadResult.available(frame)

    def _warn_timing_fallback(
        self, requested_seconds: float, minimum_step_seconds: float | None,
    ) -> None:
        """Один раз описать ограничение временной точности текущего файла."""
        if self._timing_warning_emitted:
            return
        self._timing_warning_emitted = True
        LOGGER.warning(
            "Exact video time step is unavailable; using nearest frame | "
            "file=%s | requested_step_seconds=%.6f | minimum_step_seconds=%s",
            self._current_path,
            requested_seconds,
            f"{minimum_step_seconds:.6f}" if minimum_step_seconds is not None else "unknown",
        )
