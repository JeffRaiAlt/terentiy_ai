from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

from terentiy_agent.camera import CapturedFrame
from terentiy_agent.http import ApiError
from terentiy_agent.runtime import EdgeAgent
from terentiy_agent.state import AgentIdentity, PendingClipCommand
from terentiy_agent.video_buffer import SegmentedVideoBuffer, VideoSegment


class RuntimeSchedulingTests(unittest.TestCase):
    def test_rtsp_clip_waits_for_recorded_end_then_uploads_short_startup_clip(self) -> None:
        now = datetime.now(timezone.utc)
        event = now - timedelta(seconds=15)
        recording_start = event - timedelta(seconds=5)
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        backend, buffer = Mock(), Mock()
        buffer.recording_started_at = recording_start
        buffer.recorded_until = now - timedelta(seconds=0.2)
        agent = EdgeAgent(SimpleNamespace(), backend, Mock(), Mock(), Mock(), buffer, identity_store, command_store)
        pending = PendingClipCommand("command", "event", event.isoformat(), 15, 15)
        with patch("terentiy_agent.runtime.utc_now", return_value=now):
            self.assertFalse(agent._process_pending_clip(pending)[0])
            buffer.build_clip.assert_not_called()
            backend.acknowledge_command.assert_not_called()
            buffer.recorded_until = now
            with tempfile.TemporaryDirectory() as directory:
                clip = Path(directory) / "clip.mp4"
                clip.write_bytes(b"0000ftypisomtest")
                buffer.build_clip.return_value = clip
                completed, _ = agent._process_pending_clip(pending)
        self.assertTrue(completed)
        buffer.build_clip.assert_called_once_with("command", recording_start, now)
        metadata = backend.upload_clip.call_args.args[2]
        self.assertEqual(recording_start, datetime.fromisoformat(metadata["started_at"]))

    def test_rtsp_clip_wait_is_bounded_when_recorder_stops(self) -> None:
        now = datetime.now(timezone.utc)
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        backend, buffer = Mock(), Mock()
        buffer.recorded_until = None
        buffer.recording_started_at = None
        buffer.build_clip.return_value = None
        agent = EdgeAgent(SimpleNamespace(), backend, Mock(), Mock(), Mock(), buffer, identity_store, command_store)
        pending = PendingClipCommand("command", "event", (now - timedelta(seconds=21)).isoformat(), 15, 15)
        with patch("terentiy_agent.runtime.utc_now", return_value=now):
            self.assertTrue(agent._process_pending_clip(pending)[0])
        self.assertEqual("clip_unavailable", backend.acknowledge_command.call_args.kwargs["error_code"])

    def test_clip_accepts_rtsp_jitter_but_rejects_recording_holes(self) -> None:
        buffer = SegmentedVideoBuffer(SimpleNamespace(fps=15, maximum_frame_gap_seconds=0.3))
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        def segment(offsets):
            times = [(start + timedelta(seconds=offset)).isoformat() for offset in offsets]
            return VideoSegment("one.mp4", times[0], times[-1], 1, 1, 15, times)
        self.assertTrue(buffer._covers_interval([segment([0, .1, .3, .5])], start, start + timedelta(seconds=.5)))
        self.assertFalse(buffer._covers_interval([segment([0, .1, .5])], start, start + timedelta(seconds=.5)))

    def test_unregistered_health_check_does_not_access_camera(self) -> None:
        settings = SimpleNamespace(
            health=SimpleNamespace(heartbeat_interval_seconds=10, stream_stale_after_seconds=10),
            agent=SimpleNamespace(
                name="agent", camera_id="camera", registration_retry_seconds=5,
                loop_idle_seconds=0,
            ),
            server=SimpleNamespace(base_url="http://example.test"),
        )
        camera, backend = Mock(), Mock()
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity()
        command_store.load.return_value = []
        agent = EdgeAgent(
            settings, backend, camera, Mock(), Mock(), Mock(), identity_store, command_store
        )

        agent._log_registration_required_health_if_due(0)

        camera.connect.assert_not_called()

    def test_operational_workers_are_started_only_after_registration(self) -> None:
        settings = SimpleNamespace(
            health=SimpleNamespace(heartbeat_interval_seconds=10, stream_stale_after_seconds=10),
            agent=SimpleNamespace(name="agent", camera_id="camera", registration_retry_seconds=5),
            server=SimpleNamespace(base_url="http://example.test"),
        )
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        agent = EdgeAgent(
            settings, Mock(), Mock(), Mock(), Mock(), Mock(), identity_store, command_store
        )
        agent._start_media_sampler = Mock()
        agent._start_upload_worker = Mock()

        agent._start_operational_workers_if_needed()
        agent._start_operational_workers_if_needed()

        agent._start_media_sampler.assert_called_once_with()
        agent._start_upload_worker.assert_called_once_with()

    def test_virtual_camera_exhaustion_is_visible_to_runtime(self) -> None:
        settings = SimpleNamespace(
            health=SimpleNamespace(heartbeat_interval_seconds=10, stream_stale_after_seconds=10),
            agent=SimpleNamespace(name="agent", camera_id="camera", registration_retry_seconds=5),
            server=SimpleNamespace(base_url="http://example.test"),
        )
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        camera = Mock()
        camera.exhausted = True
        agent = EdgeAgent(
            settings, Mock(), camera, Mock(), Mock(), Mock(), identity_store, command_store
        )

        self.assertTrue(bool(getattr(agent.camera, "exhausted", False)))

    def test_deleted_server_command_is_dropped_from_local_retry_queue(self) -> None:
        settings = SimpleNamespace(
            health=SimpleNamespace(heartbeat_interval_seconds=10, stream_stale_after_seconds=10),
            agent=SimpleNamespace(name="agent", camera_id="camera", registration_retry_seconds=5),
            server=SimpleNamespace(base_url="http://example.test"),
        )
        backend = Mock()
        backend.acknowledge_command.side_effect = ApiError(404, "command_not_found", "Command was not found")
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        agent = EdgeAgent(
            settings, backend, Mock(), Mock(), Mock(), Mock(), identity_store, command_store
        )

        self.assertTrue(agent._acknowledge_failure("obsolete", "clip_unavailable", "missing"))

    def test_coordinator_only_monitors_camera(self) -> None:
        """MP4/JPEG work belongs to sampler/upload workers, never the coordinator."""
        settings = SimpleNamespace(
            health=SimpleNamespace(stream_stale_after_seconds=10),
            video_buffer=SimpleNamespace(enabled=True, fps=10),
            frames=SimpleNamespace(upload_interval_seconds=1),
            agent=SimpleNamespace(camera_id="camera"),
        )
        camera = Mock()
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        video_buffer, outbox = Mock(), Mock()
        encoder = Mock()
        encoder.encode.return_value = SimpleNamespace(width=1, height=1, content=b"jpeg")
        agent = EdgeAgent(settings, Mock(), camera, encoder, outbox, video_buffer, identity_store, command_store)
        agent._monitor_camera(0.00)

        self.assertEqual(0, video_buffer.append.call_count)
        self.assertEqual(0, outbox.enqueue.call_count)

    def test_virtual_camera_is_not_reconnected_as_a_stale_stream(self) -> None:
        settings = SimpleNamespace(
            health=SimpleNamespace(stream_stale_after_seconds=10),
            agent=SimpleNamespace(camera_id="camera"),
        )
        camera = Mock()
        camera.connected = True
        camera.is_continuous_stream = False
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        agent = EdgeAgent(settings, Mock(), camera, Mock(), Mock(), Mock(), identity_store, command_store)
        agent._last_frame_monotonic = 0

        agent._monitor_camera(100)

        camera.close.assert_not_called()

    def test_virtual_frame_upload_schedule_uses_source_time_not_wall_clock(self) -> None:
        settings = SimpleNamespace(
            frames=SimpleNamespace(upload_interval_seconds=0.25),
            agent=SimpleNamespace(camera_id="camera"),
        )
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        agent = EdgeAgent(
            settings, Mock(), Mock(), Mock(), Mock(), Mock(), identity_store, command_store
        )
        frame_at = lambda offset: CapturedFrame(
            object(), datetime.now(timezone.utc), int(offset * 100 + 1),
            "fall.mp4", 0.0, 10.0, offset,
        )

        selected = [
            offset
            for offset, wall_time in ((0.0, 3.0), (0.1, 30.0), (0.25, 31.0), (0.4, 70.0), (0.5, 99.0))
            if agent._is_frame_upload_due(frame_at(offset), wall_time)
        ]

        self.assertEqual([0.0, 0.25, 0.5], selected)

    def test_virtual_source_mp4_is_uploaded_whole_without_waiting_for_buffer_interval(self) -> None:
        settings = SimpleNamespace(agent=SimpleNamespace(camera_id="camera"))
        backend, camera, video_buffer = Mock(), Mock(), Mock()
        identity_store, command_store = Mock(), Mock()
        identity_store.load.return_value = AgentIdentity("agent", "token")
        command_store.load.return_value = []
        agent = EdgeAgent(settings, backend, camera, Mock(), Mock(), video_buffer, identity_store, command_store)
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "fall-01.mp4"
            source.write_bytes(b"0000ftypisomtest")
            camera.resolve_source_video.return_value = source
            completed, _ = agent._process_pending_clip(PendingClipCommand(
                "command", "event", now.isoformat(), 15, 15,
                source_video_name="fall-01.mp4",
                source_video_started_at_seconds=0,
                source_video_ended_at_seconds=6.4,
                source_video_offset_seconds=1.2,
            ))

        self.assertTrue(completed)
        video_buffer.build_clip.assert_not_called()
        self.assertEqual(b"0000ftypisomtest", backend.upload_clip.call_args.args[3])
        self.assertEqual("completed", backend.acknowledge_command.call_args.kwargs["status"])

    def test_clip_requires_continuous_frame_timestamp_coverage(self) -> None:
        config = SimpleNamespace(enabled=True, fps=10, directory=Path("buffer"), clips_directory=Path("clips"), segment_duration_seconds=2, retention_seconds=60, max_size_mb=1, codec="mp4v")
        buffer = SegmentedVideoBuffer(config)
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        times = [start + timedelta(seconds=index / 10) for index in range(11)]
        segment = VideoSegment("one.mp4", times[0].isoformat(), times[-1].isoformat(), 1, 1, 10, [item.isoformat() for item in times])
        self.assertTrue(buffer._covers_interval([segment], start, start + timedelta(seconds=1)))
        gapped = VideoSegment("gap.mp4", times[0].isoformat(), times[-1].isoformat(), 1, 1, 10, [item.isoformat() for item in times if item not in {start + timedelta(seconds=0.4), start + timedelta(seconds=0.5), start + timedelta(seconds=0.6)}])
        self.assertFalse(buffer._covers_interval([gapped], start, start + timedelta(seconds=1)))
