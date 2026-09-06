from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from terentiy.edge.media import MlDiagnosticImageWriter, MotionDiagnosticImageWriter
from terentiy.edge.ml import PersonDetection, PersonDetectionResult
from terentiy.edge.motion import MotionDetectionResult, MotionRegion


class MlDiagnosticImageWriterTest(unittest.TestCase):
    """Проверки диагностических файлов, создаваемых после каждого инференса."""

    def test_filename_reports_person_count_and_confidence(self) -> None:
        """Отразить положительную детекцию в имени и сохранить JPEG без изменения."""
        with tempfile.TemporaryDirectory() as directory:
            writer = MlDiagnosticImageWriter(Path(directory))
            jpeg = b"\xff\xd8diagnostic\xff\xd9"
            result = PersonDetectionResult(
                success=True,
                person_present=True,
                detections=[PersonDetection((1, 2, 30, 40), 0.8764)],
            )

            saved = writer.save(
                jpeg, datetime(2026, 8, 18, 10, 20, 30, 123456, timezone.utc), result
            )

            self.assertEqual(
                "20260818T102030_123456Z_person_count-01_conf-0.876.jpg", saved.name
            )
            self.assertEqual(jpeg, saved.read_bytes())

    def test_filename_reports_no_person(self) -> None:
        """Явно пометить кадр, на котором модель не обнаружила человека."""
        with tempfile.TemporaryDirectory() as directory:
            writer = MlDiagnosticImageWriter(Path(directory))
            result = PersonDetectionResult(success=True, person_present=False)

            saved = writer.save(
                b"\xff\xd8empty\xff\xd9", datetime(2026, 8, 18, tzinfo=timezone.utc), result
            )

            self.assertIn("_no-person_count-00_conf-0.000.jpg", saved.name)


class MotionDiagnosticImageWriterTest(unittest.TestCase):
    """Проверки независимого диагностического motion-файла."""

    def test_filename_reports_motion_regions_and_changed_area(self) -> None:
        """Отразить результат motion-анализа в имени без вывода о человеке."""
        with tempfile.TemporaryDirectory() as directory:
            writer = MotionDiagnosticImageWriter(Path(directory))
            result = MotionDetectionResult(
                success=True,
                background_ready=True,
                motion_present=True,
                regions=[MotionRegion((1, 2, 30, 40), 0.0123)],
                changed_area_ratio=0.0123,
            )

            saved = writer.save(
                b"\xff\xd8motion\xff\xd9",
                datetime(2026, 8, 18, 10, 20, 30, tzinfo=timezone.utc),
                result,
            )

            self.assertIn("_motion_regions-01_changed-0.0123.jpg", saved.name)


if __name__ == "__main__":
    unittest.main()
