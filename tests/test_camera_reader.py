from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

from terentiy.common.config import CameraConfig
from terentiy.edge.camera import OpenCvRtspCamera
from terentiy.edge.frame_source import FrameReadStatus


class FakeFrame:
    """Кадр с порядковым номером для проверки выбора последнего значения."""

    def __init__(self, sequence: int) -> None:
        self.sequence = sequence

    def copy(self) -> "FakeFrame":
        """Имитировать независимую копию numpy-кадра OpenCV."""
        return FakeFrame(self.sequence)


class FakeVideoCapture:
    """Имитирует непрерывный RTSP-поток с новым кадром каждые 2 мс."""

    def __init__(self, *arguments: object) -> None:
        del arguments
        self._released = threading.Event()
        self._sequence = 0

    def isOpened(self) -> bool:
        """Тестовый поток успешно открыт."""
        return not self._released.is_set()

    def read(self) -> tuple[bool, FakeFrame | None]:
        """Вернуть следующий кадр, пока видеозахват не освобождён."""
        time.sleep(0.002)
        if self._released.is_set():
            return False, None
        self._sequence += 1
        return True, FakeFrame(self._sequence)

    def release(self) -> None:
        """Остановить тестовый поток."""
        self._released.set()


class RtspLatestFrameReaderTest(unittest.TestCase):
    """Проверка постоянного чтения RTSP независимо от частоты вызова read()."""

    def test_background_reader_returns_newest_frame_instead_of_queued_frame(self) -> None:
        """Reader должен вычитывать много кадров между двумя запросами агента."""
        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.CAP_FFMPEG = 1900  # type: ignore[attr-defined]
        fake_cv2.CAP_PROP_OPEN_TIMEOUT_MSEC = 53  # type: ignore[attr-defined]
        fake_cv2.CAP_PROP_READ_TIMEOUT_MSEC = 54  # type: ignore[attr-defined]
        fake_cv2.VideoCapture = FakeVideoCapture  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            camera = OpenCvRtspCamera(CameraConfig(
                rtsp_url="rtsp://camera/stream", open_timeout_ms=100, read_timeout_ms=100,
            ))
            camera.connect()
            first_result = camera.read()
            time.sleep(0.04)
            second_result = camera.read()
            camera.close()

        first = first_result.frame
        second = second_result.frame
        self.assertIs(first_result.status, FrameReadStatus.FRAME)
        self.assertIs(second_result.status, FrameReadStatus.FRAME)
        self.assertTrue(first_result.discontinuity)
        self.assertFalse(second_result.discontinuity)
        self.assertIsInstance(first, FakeFrame)
        self.assertIsInstance(second, FakeFrame)
        self.assertGreater(second.sequence, first.sequence + 5)
        self.assertIs(camera.read().status, FrameReadStatus.TEMPORARY_UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
