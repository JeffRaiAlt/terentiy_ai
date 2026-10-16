"""RTSP capture isolated from inference and server concerns."""

from __future__ import annotations

import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from terentiy_agent.config import CameraConfig, VirtualCameraConfig


LOGGER = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the RTSP source cannot be opened or decoded."""


@dataclass(frozen=True)
class CapturedFrame:
    """A single decoded image and its agent-side capture timestamp."""

    image: Any
    captured_at: datetime
    sequence: int
    source_video_name: str | None = None
    source_video_started_at_seconds: float | None = None
    source_video_ended_at_seconds: float | None = None
    source_video_offset_seconds: float | None = None


class RtspCameraSource:
    """Continuously drain RTSP and expose only the newest decoded frame.

    Keeping the reader in a background thread prevents FFmpeg's internal queue
    from turning an intermittent network delay into an old image upload.
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._cv2: Any | None = None
        self._capture: Any | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._first_frame_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_image: Any | None = None
        self._latest_at: datetime | None = None
        self._latest_monotonic: float | None = None
        self._sequence = 0
        self._reader_running = False

    @property
    def is_continuous_stream(self) -> bool:
        """RTSP must continuously produce frames while it is connected."""
        return True

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._reader_running and self._capture is not None

    def connect(self) -> None:
        """Open the camera and wait until at least one frame is decoded."""
        self.close()
        try:
            import cv2
        except ImportError as error:
            raise CameraError("opencv-python-headless is required for RTSP capture") from error
        self._cv2 = cv2
        capture = cv2.VideoCapture(self._config.rtsp_url)
        try:
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._config.open_timeout_ms)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._config.read_timeout_ms)
            if not capture.isOpened():
                capture.release()
                raise CameraError("Unable to open configured RTSP source")
            with self._lock:
                self._capture = capture
                self._latest_image = None
                self._latest_at = None
                self._latest_monotonic = None
                self._sequence = 0
                self._reader_running = True
                self._stop_event.clear()
                self._first_frame_event.clear()
            self._reader_thread = threading.Thread(
                target=self._read_continuously,
                name="terentiy-agent-rtsp-reader",
                daemon=True,
            )
            self._reader_thread.start()
            timeout = max(self._config.read_timeout_ms / 1000, 0.1)
            self._first_frame_event.wait(timeout)
            with self._lock:
                started = self._latest_image is not None and self._reader_running
            if not started:
                self.close()
                raise CameraError("RTSP opened but no frame was decoded before timeout")
            LOGGER.info("RTSP camera connected")
        except Exception:
            if capture is not self._capture:
                capture.release()
            raise

    def read_latest(
        self, maximum_age_seconds: float, *, after_sequence: int = 0
    ) -> CapturedFrame | None:
        """Return a new, fresh frame without copying an already handled image."""
        with self._lock:
            if (
                not self._reader_running
                or self._latest_image is None
                or self._latest_at is None
                or self._latest_monotonic is None
            ):
                return None
            age = time.monotonic() - self._latest_monotonic
            if age > maximum_age_seconds:
                return None
            if self._sequence <= after_sequence:
                return None
            return CapturedFrame(self._latest_image.copy(), self._latest_at, self._sequence)

    def close(self) -> None:
        """Stop decoding and release the underlying FFmpeg/OpenCV capture."""
        self._stop_event.set()
        with self._lock:
            capture = self._capture
            reader = self._reader_thread
        if capture is not None:
            capture.release()
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=max(self._config.read_timeout_ms / 1000, 0.1) + 0.5)
        with self._lock:
            self._capture = None
            self._reader_thread = None
            self._latest_image = None
            self._latest_at = None
            self._latest_monotonic = None
            self._reader_running = False

    def _read_continuously(self) -> None:
        failed = False
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    capture = self._capture
                if capture is None:
                    break
                received, image = capture.read()
                if not received or image is None:
                    failed = not self._stop_event.is_set()
                    break
                with self._lock:
                    self._latest_image = image
                    self._latest_at = datetime.now(timezone.utc)
                    self._latest_monotonic = time.monotonic()
                    self._sequence += 1
                self._first_frame_event.set()
        except Exception:
            failed = not self._stop_event.is_set()
            LOGGER.exception("RTSP reader failed")
        finally:
            with self._lock:
                self._reader_running = False
            self._first_frame_event.set()
            if failed:
                LOGGER.warning("RTSP reader stopped because frame decoding failed")


class VideoDirectoryCameraSource:
    """Read sorted fragments once, or watch a directory for new fragments.

    ``loop=false`` keeps the finite replay behaviour: after the known files are
    consumed, the runtime stops.  ``loop=true`` is deliberately a queue/watch
    mode, not a replay loop: each file is consumed once and the source then
    waits for a newly added file.
    """

    _extensions = frozenset({".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"})

    def __init__(self, config: VirtualCameraConfig) -> None:
        self._config, self._cv2 = config, None
        self._files: list[Any] = []
        # Only files that still physically remain in the inbox are remembered.
        # Successfully archived fragments leave the inbox and must be accepted
        # again if a later delivery reuses the same filename.
        self._retained_paths: set[Any] = set()
        self._capture: Any | None = None
        self._path: Any | None = None
        self._fps, self._frame_index, self._sequence = 0.0, 0, 0
        self._next_frame_at = 0.0
        self._timeline_start, self._timeline_end = 0.0, None
        self._exhausted = False
        self._next_scan_at = 0.0
        self._source_paths: dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        # In watch mode the virtual source is healthy even while it waits for a
        # fragment; stream_active remains false until read_latest returns one.
        return self._cv2 is not None

    @property
    def is_continuous_stream(self) -> bool:
        """A fragment inbox is allowed to be idle between independent files."""
        return False

    @property
    def exhausted(self) -> bool:
        """Whether a non-looping replay has reached its final fragment."""
        return self._exhausted

    @property
    def waiting_for_fragment(self) -> bool:
        """True when queue mode is healthy but intentionally has no frames."""
        return self._config.loop and self._capture is None

    def resolve_source_video(self, source_video_name: str) -> Any | None:
        """Find a virtual fragment while it is being read or after archival."""
        candidates = [self._source_paths.get(source_video_name)]
        if self._path is not None and self._path.name == source_video_name:
            candidates.append(self._path)
        candidates.append(self._config.directory / source_video_name)
        if self._config.archive_directory is not None:
            candidates.append(self._config.archive_directory / source_video_name)
        for candidate in candidates:
            if candidate is not None and candidate.is_file():
                return candidate
        return None

    def connect(self) -> None:
        self.close()
        self._exhausted = False
        try:
            import cv2
        except ImportError as error:
            raise CameraError("opencv-python-headless is required for virtual camera") from error
        directory = self._config.directory
        directory.mkdir(parents=True, exist_ok=True)
        # ``close()`` may be called by the runtime while it recovers from an
        # unrelated condition.  The virtual timeline describes this agent
        # session, not one decoder instance, so it must survive reconnects.
        self._cv2, self._next_scan_at = cv2, 0.0
        if not self._open_next():
            if not self._config.loop:
                self.close()
                raise CameraError(f"Virtual camera directory contains no supported video fragments: {directory}")
            LOGGER.info("Virtual camera waiting for fragments | directory=%s", directory)
            return
        LOGGER.info("Virtual camera connected | directory=%s", directory)

    def read_latest(self, maximum_age_seconds: float, *, after_sequence: int = 0) -> CapturedFrame | None:
        del maximum_age_seconds, after_sequence
        if self._capture is None:
            if not self._config.loop or not self._open_next():
                return None
        if time.monotonic() < self._next_frame_at:
            return None
        now = time.monotonic()
        while self._capture is not None:
            received, image = self._capture.read()
            if received and image is not None:
                offset = self._frame_index / self._fps
                self._frame_index, self._sequence = self._frame_index + 1, self._sequence + 1
                self._next_frame_at = now + 1.0 / self._fps
                return CapturedFrame(image, datetime.now(timezone.utc), self._sequence, self._path.name if self._path else None, self._timeline_start, self._timeline_end, offset)
            self._finish_current()
            if not self._open_next():
                if not self._config.loop:
                    self._exhausted = True
                    self.close()
                    LOGGER.info("Virtual camera exhausted; stopping replay")
                    return None
                LOGGER.info("Virtual camera queue is empty; waiting for a new fragment")
                return None
        return None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture, self._path, self._cv2 = None, None, None

    def _open_next(self) -> bool:
        if self._cv2 is None:
            return False
        now = time.monotonic()
        if now >= self._next_scan_at:
            self._refresh_files()
            self._next_scan_at = now + self._config.watch_interval_seconds
        if not self._files:
            return False
        path = self._files.pop(0)
        capture = self._cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release(); raise CameraError(f"Unable to open virtual video fragment: {path}")
        fps = float(capture.get(self._cv2.CAP_PROP_FPS))
        self._fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        frames = float(capture.get(self._cv2.CAP_PROP_FRAME_COUNT))
        self._timeline_end = self._timeline_start + frames / self._fps if frames > 0 else None
        self._capture, self._path, self._frame_index, self._next_frame_at = capture, path, 0, 0.0
        self._source_paths[path.name] = path
        LOGGER.info("Virtual video fragment opened | file=%s | timeline_start=%s | timeline_end=%s", path.name, self._timeline_start, self._timeline_end)
        return True

    def _refresh_files(self) -> None:
        self._files = sorted(
            (
                path for path in self._config.directory.iterdir()
                if path.is_file()
                and path.suffix.lower() in self._extensions
                and path not in self._retained_paths
                and path not in self._files
            ),
            key=lambda path: path.name.casefold(),
        )

    def _finish_current(self) -> None:
        """Release a fully consumed file and optionally move it out of the inbox."""
        path, capture = self._path, self._capture
        if capture is not None:
            capture.release()
        self._capture, self._path = None, None
        if path is None:
            return
        self._timeline_start = self._timeline_end or self._timeline_start
        archive_directory = self._config.archive_directory
        if archive_directory is None:
            # Without archival the completed file remains visible to the next
            # scan, so do not replay it indefinitely.
            self._retained_paths.add(path)
            return
        archive_directory.mkdir(parents=True, exist_ok=True)
        destination = archive_directory / path.name
        if destination.exists():
            destination = archive_directory / f"{path.stem}-{int(time.time() * 1000)}{path.suffix}"
        try:
            shutil.move(str(path), str(destination))
        except OSError as error:
            # Keep a file that could not be moved out of the inbox from being
            # replayed in a tight loop. It may be recovered manually later.
            self._retained_paths.add(path)
            LOGGER.warning("Virtual fragment archive deferred | file=%s | error=%s", path, error)
        else:
            self._source_paths[path.name] = destination
            LOGGER.info("Virtual video fragment archived | file=%s | destination=%s", path.name, destination)
