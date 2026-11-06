"""Long-running orchestration for the ML-free edge agent."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from terentiy_agent.camera import CameraError, RtspCameraSource
from terentiy_agent.config import AgentSettings
from terentiy_agent.http import ApiError, BackendClient
from terentiy_agent.media import FrameOutbox, JpegEncoder, MediaError
from terentiy_agent.state import (
    AgentIdentity,
    AgentIdentityStore,
    PendingClipCommand,
    PendingClipCommandStore,
)
from terentiy_agent.video_buffer import SegmentedVideoBuffer, parse_timestamp


LOGGER = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class EdgeAgent:
    """Capture, buffer and upload camera media; all ML remains on the server."""

    def __init__(
        self,
        settings: AgentSettings,
        backend: BackendClient,
        camera: Any,
        encoder: JpegEncoder,
        frame_outbox: FrameOutbox,
        video_buffer: SegmentedVideoBuffer,
        identity_store: AgentIdentityStore,
        command_store: PendingClipCommandStore,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.camera = camera
        self.encoder = encoder
        self.frame_outbox = frame_outbox
        self.video_buffer = video_buffer
        self.identity_store = identity_store
        self.command_store = command_store
        self.identity = identity_store.load()
        self.pending_commands = command_store.load()
        self._last_frame_at: datetime | None = None
        self._last_frame_monotonic: float | None = None
        self._next_registration = 0.0
        self._next_camera_connect = 0.0
        self._video_stop = threading.Event()
        self._video_thread: threading.Thread | None = None
        self._upload_stop = threading.Event()
        self._upload_thread: threading.Thread | None = None
        self._activated = threading.Event()
        if self.identity.registered:
            self._activated.set()
        self._next_heartbeat = 0.0
        self._next_command_poll = 0.0
        self._next_command_processing = 0.0
        self._next_jpeg_at = 0.0
        self._next_virtual_jpeg_source_time: float | None = None
        self._operational_workers_started = False

    def run(self) -> None:
        """Run until interrupted; temporary camera/server failures are retried."""
        LOGGER.info(
            "Agent starting | name=%s | camera=%s | server=%s | registration=%s",
            self.settings.agent.name,
            self.settings.agent.camera_id,
            self.settings.server.base_url,
            "active" if self.identity.registered else "required",
        )
        try:
            while True:
                monotonic_now = time.monotonic()
                self._register_if_due(monotonic_now)
                if not self.identity.registered:
                    self._log_registration_required_health_if_due(monotonic_now)
                    time.sleep(self.settings.agent.loop_idle_seconds)
                    continue
                self._start_operational_workers_if_needed()
                if bool(getattr(self.camera, "exhausted", False)):
                    LOGGER.info("Virtual camera replay completed; agent stopping")
                    break
                self._connect_camera_if_due(monotonic_now)
                self._monitor_camera(monotonic_now)
                self._heartbeat_if_due(monotonic_now)
                self._poll_commands_if_due(monotonic_now)
                self._process_pending_commands_if_due(monotonic_now)
                time.sleep(self.settings.agent.loop_idle_seconds)
        finally:
            self._stop_upload_worker()
            self._stop_media_sampler()
            self.camera.close()
            self.video_buffer.close()

    def _start_operational_workers_if_needed(self) -> None:
        """Start camera and media processing only after the agent is registered."""
        if self._operational_workers_started:
            return
        self._operational_workers_started = True
        self._start_media_sampler()
        self._start_upload_worker()
        LOGGER.info("Operational media processing enabled | registration=active")

    def _start_media_sampler(self) -> None:
        """Own camera frames: record MP4 and enqueue due JPEGs without HTTP."""
        self._video_stop.clear()
        self._video_thread = threading.Thread(
            target=self._sample_media_continuously,
            name="terentiy-agent-media-sampler",
            daemon=True,
        )
        self._video_thread.start()

    def _stop_media_sampler(self) -> None:
        self._video_stop.set()
        if self._video_thread is not None and self._video_thread is not threading.current_thread():
            self._video_thread.join(timeout=2)
        self._video_thread = None

    def _sample_media_continuously(self) -> None:
        """Sample fresh frames; this is the only agent thread that owns images."""
        period = (
            1.0 / self.settings.video_buffer.fps
            if self.settings.video_buffer.enabled
            else self.settings.frames.upload_interval_seconds
        )
        last_marker: tuple[int, datetime] | None = None
        while not self._video_stop.is_set():
            try:
                frame = self.camera.read_latest(
                    self.settings.health.stream_stale_after_seconds,
                    after_sequence=0,
                )
                marker = (frame.sequence, frame.captured_at) if frame is not None else None
                if frame is not None and marker != last_marker:
                    if self.settings.video_buffer.enabled:
                        self.video_buffer.append(frame.image, frame.captured_at)
                    self._last_frame_at = frame.captured_at
                    self._last_frame_monotonic = time.monotonic()
                    if self._activated.is_set() and self._is_frame_upload_due(frame, time.monotonic()):
                        self._queue_frame(frame.image, frame.captured_at, frame)
                    last_marker = marker
            except Exception as error:
                LOGGER.exception("Video recorder deferred | error=%s", error)
            self._video_stop.wait(period)

    def _is_frame_upload_due(self, frame: Any, monotonic_now: float) -> bool:
        """Вернуть, должен ли кадр попасть в outbox.

        RTSP живёт на настенных часах: его timestamp источника не определяет
        заранее известную последовательность. У virtual-камеры такая шкала есть
        в metadata MP4, поэтому именно она задаёт отбор кадров. Благодаря этому
        повторный прогон одного ролика отправляет те же source positions даже
        при другой загрузке CPU, сети или worker-а.
        """
        interval = self.settings.frames.upload_interval_seconds
        source_time = self._virtual_source_time(frame)
        if source_time is None:
            self._next_virtual_jpeg_source_time = None
            if monotonic_now < self._next_jpeg_at:
                return False
            self._next_jpeg_at = monotonic_now + interval
            return True

        next_source_time = self._next_virtual_jpeg_source_time
        # Откат означает начало новой virtual-сессии после reconnect/restart.
        if next_source_time is None or source_time < next_source_time - interval:
            next_source_time = source_time
        if source_time + 1e-9 < next_source_time:
            self._next_virtual_jpeg_source_time = next_source_time
            return False
        # Если sampling thread пропустил несколько целевых позиций, один
        # доступный source frame представляет ближайшую следующую позицию; не
        # ставим один и тот же JPEG в очередь несколько раз.
        skipped_steps = int(math.floor((source_time - next_source_time) / interval + 1e-9)) + 1
        self._next_virtual_jpeg_source_time = next_source_time + skipped_steps * interval
        return True

    @staticmethod
    def _virtual_source_time(frame: Any) -> float | None:
        """Вернуть непрерывное время MP4 только для валидного virtual-кадра."""
        start = getattr(frame, "source_video_started_at_seconds", None)
        offset = getattr(frame, "source_video_offset_seconds", None)
        if not isinstance(start, (int, float)) or not isinstance(offset, (int, float)):
            return None
        source_time = float(start) + float(offset)
        return source_time if math.isfinite(source_time) and source_time >= 0 else None

    def _start_upload_worker(self) -> None:
        """Send durable outbox entries without ever blocking camera sampling."""
        self._upload_stop.clear()
        self._upload_thread = threading.Thread(
            target=self._upload_frames_continuously,
            name="terentiy-agent-frame-upload",
            daemon=True,
        )
        self._upload_thread.start()

    def _stop_upload_worker(self) -> None:
        self._upload_stop.set()
        if self._upload_thread is not None and self._upload_thread is not threading.current_thread():
            self._upload_thread.join(timeout=self.settings.server.request_timeout_seconds + 1)
        self._upload_thread = None

    def _upload_frames_continuously(self) -> None:
        while not self._upload_stop.is_set():
            if self._activated.is_set():
                self._flush_frames()
            self._upload_stop.wait(max(0.05, min(self.settings.agent.loop_idle_seconds, 0.25)))

    def _connect_camera_if_due(self, monotonic_now: float) -> None:
        if self.camera.connected or monotonic_now < self._next_camera_connect:
            return
        try:
            self.camera.connect()
        except CameraError as error:
            self._next_camera_connect = monotonic_now + self.settings.camera.reconnect_delay_seconds
            LOGGER.warning("Camera connection deferred | error=%s", error)

    def _monitor_camera(self, monotonic_now: float) -> None:
        """Coordinator only handles stale-stream recovery; it never reads images."""
        # A directory inbox has no requirement to continuously produce frames:
        # its last timestamp can legitimately be old when the next fragment
        # arrives.  Treating that interval as a stale RTSP stream can close a
        # just-opened fragment before the sampler reads its first frame.
        if not bool(getattr(self.camera, "is_continuous_stream", True)):
            return
        if self.camera.connected and self._last_frame_monotonic is not None:
            if monotonic_now - self._last_frame_monotonic > self.settings.health.stream_stale_after_seconds:
                LOGGER.warning("Camera stream is stale; reconnecting")
                self.camera.close()
                self._next_camera_connect = monotonic_now + self.settings.camera.reconnect_delay_seconds

    def _register_if_due(self, monotonic_now: float) -> None:
        if self.identity.registered or monotonic_now < self._next_registration:
            return
        try:
            response = self.backend.activate(
                agent_name=self.settings.agent.name,
                camera_id=self.settings.agent.camera_id,
                software_version=self.settings.agent.software_version,
                installation_code=self.settings.agent.installation_code,
            )
            identity = AgentIdentity(
                agent_id=str(response["agent_id"]), device_token=str(response["device_token"])
            )
            if not identity.registered:
                raise ValueError("Activation response contains an empty identity")
            self.identity_store.save(identity)
            self.identity = identity
            self._activated.set()
            LOGGER.info("Agent activated | agent_id=%s", identity.agent_id)
        except (ApiError, KeyError, TypeError, ValueError) as error:
            self._next_registration = monotonic_now + self.settings.agent.registration_retry_seconds
            LOGGER.warning(
                "Registration required; camera and media processing are blocked "
                "| retry_after_seconds=%s | error=%s",
                self.settings.agent.registration_retry_seconds,
                error,
            )

    def _log_registration_required_health_if_due(self, monotonic_now: float) -> None:
        """Log local health while no server identity exists for a remote heartbeat."""
        if monotonic_now < self._next_heartbeat:
            return
        self._next_heartbeat = monotonic_now + self.settings.health.heartbeat_interval_seconds
        LOGGER.warning(
            "Health check | registration=required | camera_started=false "
            "| camera_connected=false | stream_active=false | queue_size=%s",
            self.frame_outbox.pending_count(),
        )

    def _queue_frame(self, image: Any, captured_at: datetime, frame: Any) -> None:
        try:
            encoded = self.encoder.encode(image)
            metadata = {
                "frame_id": str(uuid.uuid4()),
                "camera_id": self.settings.agent.camera_id,
                "captured_at": utc_iso(captured_at),
                "width": encoded.width,
                "height": encoded.height,
            }
            # These fields are absent for RTSP.  They make local replay frames
            # traceable to the exact source fragment without changing the API
            # contract for production cameras.
            if frame.source_video_name is not None:
                metadata.update({
                    "source_video_name": frame.source_video_name,
                    "source_video_started_at_seconds": frame.source_video_started_at_seconds,
                    "source_video_ended_at_seconds": frame.source_video_ended_at_seconds,
                    "source_video_offset_seconds": frame.source_video_offset_seconds,
                })
            self.frame_outbox.enqueue(metadata, encoded.content)
        except (MediaError, OSError) as error:
            LOGGER.warning("Frame was not queued | error=%s", error)

    def _flush_frames(self) -> None:
        assert self.identity.agent_id is not None
        assert self.identity.device_token is not None

        def upload(metadata: dict[str, Any], content: bytes) -> None:
            self.backend.upload_frame(
                self.identity.agent_id or "", self.identity.device_token or "", metadata, content
            )

        delivered = self.frame_outbox.flush(
            upload, maximum=self.settings.frames.upload_batch_size
        )
        if delivered:
            LOGGER.debug("Uploaded queued frames | count=%s", delivered)

    def _heartbeat_if_due(self, monotonic_now: float) -> None:
        if monotonic_now < self._next_heartbeat:
            return
        self._next_heartbeat = monotonic_now + self.settings.health.heartbeat_interval_seconds
        assert self.identity.agent_id is not None
        assert self.identity.device_token is not None
        stream_active = (
            self._last_frame_monotonic is not None
            and monotonic_now - self._last_frame_monotonic
            <= self.settings.health.stream_stale_after_seconds
        )
        payload = {
            "reported_at": utc_iso(utc_now()),
            "agent_online": True,
            "camera_connected": self.camera.connected,
            "stream_active": stream_active,
            "queue_size": self.frame_outbox.pending_count(),
            "software_version": self.settings.agent.software_version,
            "last_frame_at": utc_iso(self._last_frame_at) if self._last_frame_at else None,
        }
        try:
            self.backend.report_status(
                self.identity.agent_id, self.identity.device_token, payload
            )
        except ApiError as error:
            LOGGER.warning(
                "Health check deferred | registration=active | camera_connected=%s "
                "| stream_active=%s | queue_size=%s | error=%s",
                payload["camera_connected"], payload["stream_active"], payload["queue_size"], error,
            )
        else:
            LOGGER.info(
                "Health check reported | registration=active | camera_connected=%s "
                "| stream_active=%s | queue_size=%s",
                payload["camera_connected"], payload["stream_active"], payload["queue_size"],
            )

    def _poll_commands_if_due(self, monotonic_now: float) -> None:
        if monotonic_now < self._next_command_poll:
            return
        self._next_command_poll = monotonic_now + self.settings.commands.poll_interval_seconds
        assert self.identity.agent_id is not None
        assert self.identity.device_token is not None
        try:
            commands = self.backend.poll_commands(
                self.identity.agent_id, self.identity.device_token, self.settings.commands.poll_limit
            )
        except ApiError as error:
            LOGGER.warning("Command polling deferred | error=%s", error)
            return
        known_ids = {command.command_id for command in self.pending_commands}
        changed = False
        for command in commands:
            command_id = str(command.get("id", ""))
            if not command_id or command_id in known_ids:
                continue
            if command.get("type") != "upload_clip":
                self._acknowledge_failure(
                    command_id, "unsupported_command", "Only upload_clip is supported"
                )
                continue
            try:
                pending = self._parse_clip_command(command)
            except (KeyError, TypeError, ValueError) as error:
                self._acknowledge_failure(command_id, "invalid_command", str(error))
                continue
            self.pending_commands.append(pending)
            known_ids.add(pending.command_id)
            changed = True
            LOGGER.info("Clip command accepted | command_id=%s | event_id=%s", pending.command_id, pending.event_id)
        if changed:
            self.command_store.save(self.pending_commands)

    def _parse_clip_command(self, command: dict[str, Any]) -> PendingClipCommand:
        payload = command["payload"]
        if not isinstance(payload, dict):
            raise ValueError("command payload must be an object")
        pending = PendingClipCommand(
            command_id=str(command["id"]),
            event_id=str(payload["event_id"]),
            captured_at=str(payload["captured_at"]),
            before_seconds=float(payload["before_seconds"]),
            after_seconds=float(payload["after_seconds"]),
            source_video_name=str(payload["source_video_name"]) if payload.get("source_video_name") else None,
            source_video_started_at_seconds=float(payload["source_video_started_at_seconds"]) if payload.get("source_video_started_at_seconds") is not None else None,
            source_video_ended_at_seconds=float(payload["source_video_ended_at_seconds"]) if payload.get("source_video_ended_at_seconds") is not None else None,
            source_video_offset_seconds=float(payload["source_video_offset_seconds"]) if payload.get("source_video_offset_seconds") is not None else None,
        )
        if not pending.command_id or not pending.event_id:
            raise ValueError("command id and event_id must not be empty")
        if pending.before_seconds < 0 or pending.after_seconds < 0:
            raise ValueError("clip durations must not be negative")
        parse_timestamp(pending.captured_at)
        return pending

    def _process_pending_commands_if_due(self, monotonic_now: float) -> None:
        if monotonic_now < self._next_command_processing:
            return
        self._next_command_processing = monotonic_now + self.settings.commands.retry_interval_seconds
        remaining: list[PendingClipCommand] = []
        changed = False
        for pending in self.pending_commands:
            completed, updated = self._process_pending_clip(pending)
            if not completed:
                remaining.append(updated)
            if completed or updated != pending:
                changed = True
        if changed or len(remaining) != len(self.pending_commands):
            self.pending_commands = remaining
            self.command_store.save(self.pending_commands)

    def _process_pending_clip(
        self, pending: PendingClipCommand
    ) -> tuple[bool, PendingClipCommand]:
        try:
            event_at = parse_timestamp(pending.captured_at)
        except ValueError:
            return (
                self._acknowledge_failure(
                    pending.command_id, "invalid_command", "captured_at is not a valid UTC timestamp"
                ),
                pending,
            )
        start_at = event_at - timedelta(seconds=pending.before_seconds)
        end_at = event_at + timedelta(seconds=pending.after_seconds)
        clip_path = Path(pending.clip_path) if pending.clip_path else None
        source_clip = pending.source_video_name is not None
        if source_clip:
            source_path = getattr(self.camera, "resolve_source_video", lambda _name: None)(pending.source_video_name)
            if source_path is None:
                LOGGER.info("Virtual source fragment not available yet | command_id=%s | file=%s", pending.command_id, pending.source_video_name)
                return False, pending
            clip_path = Path(source_path)
            if clip_path.suffix.lower() != ".mp4":
                return (self._acknowledge_failure(pending.command_id, "unsupported_source_video", "Virtual source fragment must be an MP4 file"), pending)
            offset = pending.source_video_offset_seconds
            duration = None
            if pending.source_video_started_at_seconds is not None and pending.source_video_ended_at_seconds is not None:
                duration = pending.source_video_ended_at_seconds - pending.source_video_started_at_seconds
            if offset is not None and duration is not None and duration >= 0:
                start_at, end_at = event_at - timedelta(seconds=offset), event_at - timedelta(seconds=offset) + timedelta(seconds=duration)
        elif utc_now() < end_at:
            return False, pending
        if not source_clip and (clip_path is None or not clip_path.is_file()):
            # Wall time can reach the end before the sampler records that frame.
            recorded_until = self.video_buffer.recorded_until
            if (recorded_until is None or recorded_until < end_at) and utc_now() < end_at + timedelta(seconds=5):
                return False, pending
            recording_start = self.video_buffer.recording_started_at
            if recording_start is not None and start_at < recording_start <= event_at:
                LOGGER.warning("Clip prehistory shortened at recorder startup | command_id=%s | requested_start=%s | actual_start=%s", pending.command_id, start_at, recording_start)
                start_at = recording_start
                pending = replace(pending, before_seconds=(event_at - start_at).total_seconds())
            try:
                clip_path = self.video_buffer.build_clip(pending.command_id, start_at, end_at)
            except Exception as error:
                LOGGER.exception("Clip generation deferred | command_id=%s | error=%s", pending.command_id, error)
                return False, pending
            if clip_path is None:
                return (
                    self._acknowledge_failure(
                        pending.command_id,
                        "clip_unavailable",
                        "Requested time range is not available in the local video buffer",
                    ),
                    pending,
                )
            updated = replace(pending, clip_path=str(clip_path))
            pending = updated
        assert clip_path is not None
        assert self.identity.agent_id is not None
        assert self.identity.device_token is not None
        try:
            response = self.backend.upload_clip(
                self.identity.agent_id,
                self.identity.device_token,
                {
                    "command_id": pending.command_id,
                    "event_id": pending.event_id,
                    "captured_at": pending.captured_at,
                    "started_at": utc_iso(start_at),
                    "ended_at": utc_iso(end_at),
                },
                clip_path.read_bytes(),
            )
            self.backend.acknowledge_command(
                self.identity.agent_id,
                self.identity.device_token,
                pending.command_id,
                status="completed",
                result=response,
            )
        except (ApiError, OSError) as error:
            LOGGER.warning("Clip upload deferred | command_id=%s | error=%s", pending.command_id, error)
            return False, pending
        if not source_clip:
            clip_path.unlink(missing_ok=True)
        LOGGER.info("Clip command completed | command_id=%s | source=%s", pending.command_id, "virtual_fragment" if source_clip else "video_buffer")
        return True, pending

    def _acknowledge_failure(self, command_id: str, code: str, message: str) -> bool:
        assert self.identity.agent_id is not None
        assert self.identity.device_token is not None
        try:
            self.backend.acknowledge_command(
                self.identity.agent_id,
                self.identity.device_token,
                command_id,
                status="failed",
                error_code=code,
                error_message=message,
            )
            LOGGER.warning("Command failed | command_id=%s | code=%s", command_id, code)
            return True
        except ApiError as error:
            # The server may have been deliberately cleaned while this agent
            # retained its durable local command queue.  A deleted command can
            # never be acknowledged, so retaining it would create an endless
            # warning every retry interval.
            if error.status == 404 and error.code == "command_not_found":
                LOGGER.info(
                    "Dropping obsolete local command | command_id=%s | server_code=%s",
                    command_id,
                    error.code,
                )
                return True
            LOGGER.warning("Command failure acknowledgement deferred | command_id=%s | error=%s", command_id, error)
            return False
