"""Segmented local video ring buffer and clip export for server commands."""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from terentiy_agent.config import VideoBufferConfig


LOGGER = logging.getLogger(__name__)
_SAFE_FILE_PART = re.compile(r"[^A-Za-z0-9_.-]+")


def _to_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_timestamp(value: str) -> datetime:
    """Parse an API UTC timestamp into a timezone-aware datetime."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class VideoSegment:
    path: str
    started_at: str
    ended_at: str
    width: int
    height: int
    fps: float
    frame_times: list[str] = field(default_factory=list)

    @property
    def started(self) -> datetime:
        return parse_timestamp(self.started_at)

    @property
    def ended(self) -> datetime:
        return parse_timestamp(self.ended_at)


class SegmentedVideoBuffer:
    """Keep a bounded sequence of small MP4 segments on the edge device."""

    def __init__(self, config: VideoBufferConfig) -> None:
        self.config = config
        self._cv2: Any | None = None
        self._writer: Any | None = None
        self._partial_path: Path | None = None
        self._final_path: Path | None = None
        self._started_at: datetime | None = None
        self._last_at: datetime | None = None
        self._size: tuple[int, int] | None = None
        self._frame_times: list[datetime] = []
        self._lock = threading.RLock()
        self._recording_started_at: datetime | None = None
        self._recorded_until: datetime | None = None

    @property
    def recording_started_at(self) -> datetime | None:
        with self._lock:
            return self._recording_started_at

    @property
    def recorded_until(self) -> datetime | None:
        with self._lock:
            return self._recorded_until

    def append(self, image: Any, captured_at: datetime) -> None:
        """Append a newly decoded camera frame to the current segment."""
        with self._lock:
            if not self.config.enabled:
                return
            captured_at = captured_at.astimezone(timezone.utc)
            height, width = image.shape[:2]
            if self._writer is not None and (
                self._started_at is None
                or captured_at - self._started_at >= timedelta(seconds=self.config.segment_duration_seconds)
                or self._size != (width, height)
            ):
                self._finalize(self._last_at or captured_at)
            if self._writer is None:
                self._open_segment(captured_at, width, height)
            assert self._writer is not None
            self._writer.write(image)
            self._last_at = captured_at
            self._frame_times.append(captured_at)
            if self._recording_started_at is None:
                self._recording_started_at = captured_at
            self._recorded_until = captured_at

    def seal(self) -> None:
        """Finish the live segment so a command can include its latest frames."""
        with self._lock:
            if self._writer is not None:
                self._finalize(self._last_at or datetime.now(timezone.utc))

    def build_clip(
        self, command_id: str, start_at: datetime, end_at: datetime
    ) -> Path | None:
        """Export the requested time window, re-encoding selected ring segments."""
        if not self.config.enabled:
            return None
        with self._lock:
            self.seal()
            segments = [
                segment for segment in self._load_segments()
                if segment.ended >= start_at and segment.started <= end_at
            ]
            if not self._covers_interval(segments, start_at, end_at):
                LOGGER.warning("Requested clip interval is incomplete | start=%s | end=%s", start_at, end_at)
                return None
            return self._build_clip(command_id, start_at, end_at, segments)

    def _build_clip(self, command_id: str, start_at: datetime, end_at: datetime, segments: list[VideoSegment]) -> Path | None:
        safe_command_id = _SAFE_FILE_PART.sub("_", command_id).strip("._") or "clip"
        output_path = self.config.clips_directory / f"{safe_command_id}.mp4"
        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(output_path.stem + ".partial.mp4")
        temporary_path.unlink(missing_ok=True)
        writer: Any | None = None
        try:
            cv2 = self._get_cv2()
            for segment in sorted(segments, key=lambda item: item.started_at):
                segment_path = self.config.directory / segment.path
                capture = cv2.VideoCapture(str(segment_path))
                if not capture.isOpened():
                    LOGGER.warning("Skipping unreadable video buffer segment %s", segment_path)
                    capture.release()
                    continue
                fps = float(capture.get(cv2.CAP_PROP_FPS)) or segment.fps
                frame_index = 0
                try:
                    while True:
                        received, image = capture.read()
                        if not received or image is None:
                            break
                        if frame_index >= len(segment.frame_times):
                            raise RuntimeError(f"Video segment frame metadata is incomplete: {segment.path}")
                        frame_at = parse_timestamp(segment.frame_times[frame_index])
                        frame_index += 1
                        if frame_at < start_at or frame_at > end_at:
                            continue
                        if writer is None:
                            height, width = image.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*self.config.codec)
                            writer = cv2.VideoWriter(
                                str(temporary_path), fourcc, self.config.fps, (width, height)
                            )
                            if not writer.isOpened():
                                raise RuntimeError("Unable to create requested MP4 clip")
                        writer.write(image)
                finally:
                    capture.release()
            if writer is None:
                return None
            writer.release()
            writer = None
            temporary_path.replace(output_path)
            return output_path
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()

    def _covers_interval(self, segments: list[VideoSegment], start_at: datetime, end_at: datetime) -> bool:
        """Require timestamp-level coverage, not just overlapping MP4 files."""
        frame_times = sorted(
            parse_timestamp(value)
            for segment in segments
            for value in segment.frame_times
            if start_at <= parse_timestamp(value) <= end_at
        )
        # Codec FPS is not the measured camera cadence. Allow bounded RTSP and
        # scheduler jitter while still rejecting holes and missing metadata.
        tolerance = timedelta(seconds=max(
            2.5 / self.config.fps,
            getattr(self.config, "maximum_frame_gap_seconds", 0.3),
        ))
        if not frame_times or frame_times[0] > start_at + tolerance or frame_times[-1] < end_at - tolerance:
            LOGGER.warning("Clip boundary coverage missing | requested=%s..%s | available=%s..%s", start_at, end_at, frame_times[0] if frame_times else None, frame_times[-1] if frame_times else None)
            return False
        largest_gap = max((current - previous for previous, current in zip(frame_times, frame_times[1:])), default=timedelta())
        if largest_gap > tolerance:
            LOGGER.warning("Clip contains recording gap | gap_seconds=%.3f | tolerance_seconds=%.3f", largest_gap.total_seconds(), tolerance.total_seconds())
            return False
        return True

    def cleanup(self, now: datetime | None = None) -> None:
        """Enforce both retention time and maximum disk consumption."""
        if not self.config.enabled:
            return
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        segments = sorted(self._load_segments(), key=lambda item: item.ended_at)
        expired = now - timedelta(seconds=self.config.retention_seconds)
        for segment in list(segments):
            if segment.ended < expired:
                self._remove_segment(segment)
                segments.remove(segment)
        maximum = self.config.max_size_mb * 1024 * 1024
        total_size = sum(
            (self.config.directory / segment.path).stat().st_size
            for segment in segments
            if (self.config.directory / segment.path).exists()
        )
        while segments and total_size > maximum:
            segment = segments.pop(0)
            path = self.config.directory / segment.path
            total_size -= path.stat().st_size if path.exists() else 0
            self._remove_segment(segment)

    def close(self) -> None:
        self.seal()

    def _open_segment(self, captured_at: datetime, width: int, height: int) -> None:
        cv2 = self._get_cv2()
        self.config.directory.mkdir(parents=True, exist_ok=True)
        key = captured_at.strftime("%Y%m%dT%H%M%S%fZ")
        self._final_path = self.config.directory / f"segment-{key}.mp4"
        self._partial_path = self.config.directory / f"segment-{key}.partial.mp4"
        self._partial_path.unlink(missing_ok=True)
        writer = cv2.VideoWriter(
            str(self._partial_path),
            cv2.VideoWriter_fourcc(*self.config.codec),
            self.config.fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Unable to create ring-buffer segment: {self._partial_path}")
        self._writer = writer
        self._started_at = captured_at
        self._last_at = None
        self._size = (width, height)

    def _finalize(self, ended_at: datetime) -> None:
        assert self._writer is not None
        assert self._partial_path is not None
        assert self._final_path is not None
        assert self._started_at is not None
        assert self._size is not None
        self._writer.release()
        self._partial_path.replace(self._final_path)
        segment = VideoSegment(
            path=self._final_path.name,
            started_at=_to_iso(self._started_at),
            ended_at=_to_iso(ended_at),
            width=self._size[0],
            height=self._size[1],
            fps=self.config.fps,
            frame_times=[_to_iso(value) for value in self._frame_times],
        )
        metadata_path = self._final_path.with_suffix(".json")
        temporary_metadata_path = metadata_path.with_suffix(".json.tmp")
        temporary_metadata_path.write_text(
            json.dumps(asdict(segment), sort_keys=True), encoding="utf-8"
        )
        temporary_metadata_path.replace(metadata_path)
        self._writer = None
        self._partial_path = None
        self._final_path = None
        self._started_at = None
        self._last_at = None
        self._size = None
        self._frame_times = []
        self.cleanup(ended_at)

    def _load_segments(self) -> list[VideoSegment]:
        if not self.config.directory.exists():
            return []
        result: list[VideoSegment] = []
        for metadata_path in self.config.directory.glob("segment-*.json"):
            try:
                value = json.loads(metadata_path.read_text(encoding="utf-8"))
                segment = VideoSegment(**value)
                if (self.config.directory / segment.path).is_file():
                    result.append(segment)
            except (OSError, ValueError, TypeError) as error:
                LOGGER.warning("Skipping invalid video segment metadata %s: %s", metadata_path, error)
        return result

    def _remove_segment(self, segment: VideoSegment) -> None:
        (self.config.directory / segment.path).unlink(missing_ok=True)
        (self.config.directory / segment.path).with_suffix(".json").unlink(missing_ok=True)

    def _get_cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError("opencv-python-headless is required for video buffering") from error
            self._cv2 = cv2
        return self._cv2
