"""JPEG encoding and a bounded, durable local frame outbox."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


LOGGER = logging.getLogger(__name__)


class MediaError(RuntimeError):
    """A frame could not be encoded or queued locally."""


@dataclass(frozen=True)
class EncodedFrame:
    content: bytes
    width: int
    height: int


class JpegEncoder:
    """Resize only when needed, then encode a camera frame for HTTP upload."""

    def __init__(self, quality: int, max_width: int, max_height: int) -> None:
        self.quality = quality
        self.max_width = max_width
        self.max_height = max_height

    def encode(self, image: Any) -> EncodedFrame:
        try:
            import cv2
        except ImportError as error:
            raise MediaError("opencv-python-headless is required for JPEG encoding") from error
        if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
            raise MediaError("Camera frame is not an image")
        height, width = image.shape[:2]
        scale = min(self.max_width / width, self.max_height / height, 1.0)
        if scale < 1.0:
            image = cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            height, width = image.shape[:2]
        success, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        )
        if not success:
            raise MediaError("OpenCV failed to encode a JPEG frame")
        return EncodedFrame(encoded.tobytes(), int(width), int(height))


def _write_bytes_atomically(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def _write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    _write_bytes_atomically(
        path, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


class FrameOutbox:
    """A disk-backed FIFO of frames that survives an offline server or restart."""

    def __init__(self, directory: Path, max_pending_frames: int, max_size_mb: int) -> None:
        self.directory = directory
        self.max_pending_frames = max_pending_frames
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self._lock = threading.Lock()

    def enqueue(self, metadata: dict[str, Any], content: bytes) -> None:
        with self._lock:
            frame_id = str(metadata["frame_id"])
            if not frame_id or any(character not in "0123456789abcdef-" for character in frame_id.lower()):
                raise MediaError("frame_id must be a UUID-like value")
            self.directory.mkdir(parents=True, exist_ok=True)
            image_path = self.directory / f"{frame_id}.jpg"
            metadata_path = self.directory / f"{frame_id}.json"
            _write_bytes_atomically(image_path, content)
            _write_json_atomically(metadata_path, metadata)
            self._prune()

    def flush(
        self,
        upload: Callable[[dict[str, Any], bytes], None],
        *,
        maximum: int,
    ) -> int:
        """Upload in order until the first failure; then preserve remaining work."""
        delivered = 0
        while delivered < maximum:
            # Hold the filesystem lock only while taking a durable snapshot of
            # one entry.  HTTP may block for seconds; keeping the lock during
            # it would stop the sampler from enqueueing future JPEGs.
            with self._lock:
                paths = self._metadata_paths()
                if not paths:
                    return delivered
                metadata_path = paths[0]
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    frame_id = str(metadata["frame_id"])
                    image_path = self.directory / f"{frame_id}.jpg"
                    content = image_path.read_bytes()
                except Exception as error:
                    LOGGER.warning("Frame outbox entry is unreadable | entry=%s | error=%s", metadata_path.name, error)
                    return delivered
            try:
                upload(metadata, content)
            except Exception as error:
                LOGGER.warning("Frame outbox upload deferred | entry=%s | error=%s", metadata_path.name, error)
                return delivered
            with self._lock:
                image_path.unlink(missing_ok=True)
                metadata_path.unlink(missing_ok=True)
            delivered += 1
        return delivered

    def pending_count(self) -> int:
        with self._lock:
            return len(self._metadata_paths())

    def _metadata_paths(self) -> list[Path]:
        if not self.directory.exists():
            return []
        # UUIDs are intentionally random, so their names cannot represent FIFO order.
        # Filesystem timestamps are assigned by the same atomic enqueue operation.
        return sorted(
            self.directory.glob("*.json"),
            key=lambda item: (item.stat().st_mtime_ns, item.name),
        )

    def _prune(self) -> None:
        paths = self._metadata_paths()
        total_size = sum(item.stat().st_size for item in self.directory.glob("*.jpg"))
        while paths and (len(paths) > self.max_pending_frames or total_size > self.max_size_bytes):
            metadata_path = paths.pop(0)
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                image_path = self.directory / f"{metadata['frame_id']}.jpg"
                total_size -= image_path.stat().st_size if image_path.exists() else 0
                image_path.unlink(missing_ok=True)
                metadata_path.unlink(missing_ok=True)
                LOGGER.warning("Dropped oldest queued frame because local outbox is full")
            except (OSError, ValueError, KeyError, TypeError) as error:
                LOGGER.warning("Removing invalid frame outbox entry %s: %s", metadata_path, error)
                metadata_path.unlink(missing_ok=True)
