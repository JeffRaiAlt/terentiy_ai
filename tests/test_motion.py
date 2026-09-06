from __future__ import annotations

import unittest

import numpy as np

from terentiy.common.config import MotionConfig
from terentiy.motion.model import OpenCvFrameDifferenceMotionModel


class OpenCvFrameDifferenceMotionModelTest(unittest.TestCase):
    """Проверки последовательного сравнения кадров без YOLO."""

    def _model(self) -> OpenCvFrameDifferenceMotionModel:
        """Создать детерминированную модель для небольших тестовых кадров."""
        return OpenCvFrameDifferenceMotionModel(MotionConfig(
            processing_width=100,
            pixel_threshold=10,
            min_area_ratio=0.005,
            ignore_top_ratio=0.1,
            blur_kernel_size=1,
            dilation_iterations=0,
        ))

    def test_first_and_identical_frame_do_not_report_motion(self) -> None:
        """Первый кадр только инициализирует сравнение, одинаковый не меняется."""
        model = self._model()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        first = model.analyze(frame)
        second = model.analyze(frame.copy())

        self.assertFalse(first.background_ready)
        self.assertEqual([], first.regions)
        self.assertTrue(second.background_ready)
        self.assertEqual([], second.regions)
        self.assertEqual(0.0, second.changed_area_ratio)

    def test_changed_rectangle_is_reported_in_original_coordinates(self) -> None:
        """Достаточно крупное изменение ниже служебной зоны становится bbox."""
        model = self._model()
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = before.copy()
        after[30:60, 20:50] = 255

        model.analyze(before)
        result = model.analyze(after)

        self.assertTrue(result.background_ready)
        self.assertEqual(1, len(result.regions))
        x1, y1, x2, y2 = result.regions[0].bbox_xyxy
        self.assertEqual((20.0, 30.0, 50.0, 60.0), (x1, y1, x2, y2))
        self.assertGreater(result.changed_area_ratio, 0.0)

    def test_changes_in_ignored_top_band_are_not_reported(self) -> None:
        """Встроенные часы камеры не должны создавать область движения."""
        model = self._model()
        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = before.copy()
        after[0:8, 10:90] = 255

        model.analyze(before)
        result = model.analyze(after)

        self.assertTrue(result.background_ready)
        self.assertEqual([], result.regions)


if __name__ == "__main__":
    unittest.main()
