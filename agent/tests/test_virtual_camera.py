from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from terentiy_agent.camera import VideoDirectoryCameraSource


class _FakeCapture:
    def __init__(self) -> None:
        self.frames = [object()]
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, property_id: int) -> float:
        return 10.0 if property_id == _FakeCv2.CAP_PROP_FPS else 1.0

    def read(self) -> tuple[bool, object | None]:
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self) -> None:
        self.released = True


class _FakeCv2:
    CAP_PROP_FPS = 1
    CAP_PROP_FRAME_COUNT = 2

    @staticmethod
    def VideoCapture(path: str) -> _FakeCapture:
        return _FakeCapture()


class VirtualCameraWatchTests(unittest.TestCase):
    def test_loop_mode_waits_for_a_new_fragment_and_archives_it_after_playback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inbox = Path(directory) / "inbox"
            archive = Path(directory) / "archive"
            camera = VideoDirectoryCameraSource(
                SimpleNamespace(
                    directory=inbox,
                    loop=True,
                    archive_directory=archive,
                    watch_interval_seconds=0,
                )
            )
            with patch.dict(sys.modules, {"cv2": _FakeCv2}):
                camera.connect()
                self.assertTrue(camera.connected)
                self.assertIsNone(camera.read_latest(1))

                inbox.mkdir(exist_ok=True)
                (inbox / "demo-01.mp4").write_bytes(b"video")
                frame = camera.read_latest(1)
                self.assertIsNotNone(frame)
                self.assertEqual("demo-01.mp4", frame.source_video_name)
                self.assertEqual(inbox / "demo-01.mp4", camera.resolve_source_video("demo-01.mp4"))

                camera._next_frame_at = 0  # Advance the fake source beyond its FPS interval.
                self.assertIsNone(camera.read_latest(1))
                self.assertTrue((archive / "demo-01.mp4").is_file())
                self.assertFalse((inbox / "demo-01.mp4").exists())
                self.assertEqual(archive / "demo-01.mp4", camera.resolve_source_video("demo-01.mp4"))
                self.assertTrue(camera.connected)
                self.assertFalse(camera.exhausted)

                # Inbox deliveries may reuse a filename after the previous
                # file was archived. A path is not a fragment identity.
                (inbox / "demo-01.mp4").write_bytes(b"new video")
                repeated = camera.read_latest(1)
                self.assertIsNotNone(repeated)
                self.assertEqual("demo-01.mp4", repeated.source_video_name)

    def test_reconnect_keeps_the_fragment_timeline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inbox = Path(directory) / "inbox"
            inbox.mkdir()
            (inbox / "first.mp4").write_bytes(b"video")
            camera = VideoDirectoryCameraSource(
                SimpleNamespace(
                    directory=inbox,
                    loop=True,
                    archive_directory=None,
                    watch_interval_seconds=0,
                )
            )
            with patch.dict(sys.modules, {"cv2": _FakeCv2}):
                camera.connect()
                first = camera.read_latest(1)
                self.assertIsNotNone(first)
                camera._next_frame_at = 0
                camera.read_latest(1)
                self.assertEqual(0.1, camera._timeline_start)

                camera.close()
                (inbox / "second.mp4").write_bytes(b"video")
                camera.connect()
                second = camera.read_latest(1)

        self.assertIsNotNone(second)
        self.assertEqual(0.1, second.source_video_started_at_seconds)
        self.assertFalse(camera.is_continuous_stream)
