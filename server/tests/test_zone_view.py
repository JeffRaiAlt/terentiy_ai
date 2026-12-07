"""Registration needs the worker's OpenCV extra."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from terentiy_server.application.zone_view import ZoneViewTracker
from terentiy_server.config.settings import MonitoringConfig

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


@unittest.skipIf(cv2 is None, "OpenCV worker extra is not installed")
class ZoneViewTests(unittest.TestCase):
    def setUp(self) -> None:
        random = np.random.default_rng(42)
        image = np.full((480, 640), 40, dtype=np.uint8)
        for x, y in random.integers([15, 15], [625, 465], (420, 2)):
            value = int(random.integers(70, 255))
            cv2.rectangle(image, (int(x), int(y)), (int(x + 5), int(y + 7)), value, -1)

        self.image = image
        self.storage = Mock()
        self.uow = Mock()
        self.uow.frames.media.side_effect = lambda media_id: SimpleNamespace(storage_key=media_id)
        self.tracker = ZoneViewTracker(self.storage, MonitoringConfig())
        self.polygon = [[0.30, 0.55], [0.55, 0.55], [0.55, 0.8], [0.30, 0.8]]

    def project(self, target):
        images = {"reference": self.image, "current": target}
        self.storage.read.side_effect = lambda key: cv2.imencode(".jpg", images[key])[1].tobytes()
        reference = self.tracker._features("reference", self.uow)
        current = self.tracker._features("current", self.uow)
        return self.tracker._polygon(self.polygon, self.tracker._transform(reference, current))

    def test_small_translation_moves_the_polygon(self) -> None:
        matrix = np.float32([[1, 0, 19], [0, 1, -11]])
        target = cv2.warpAffine(self.image, matrix, (640, 480))
        expected = np.asarray(self.polygon) + [19 / 640, -11 / 480]
        np.testing.assert_allclose(self.project(target)[0], expected, atol=0.005)

    def test_edge_match_tolerates_local_lighting_and_scene_changes(self) -> None:
        matrix = np.float32([[1, 0, 7], [0, 1, 3]])
        target = cv2.warpAffine(self.image, matrix, (640, 480))
        target = np.clip(target.astype(np.float32) * 0.6 + 45, 0, 255).astype(np.uint8)
        target[80:300, 240:420] = 130
        expected = np.asarray(self.polygon) + [7 / 640, 3 / 480]
        with patch.object(self.tracker, "_descriptor_pairs", return_value=None):
            np.testing.assert_allclose(self.project(target)[0], expected, atol=0.005)

    def test_small_view_change_preserves_a_zone_at_the_edge(self) -> None:
        polygon = [[0.35, 0.84], [0.51, 0.84], [0.55, 0.98], [0.33, 0.98]]
        support = np.array([[0.5, 0.82], [0.59, 0.90], [0.19, 0.69], [0.70, 0.48]])
        moved = self.tracker._polygon(polygon, (lambda points: points + [0.0, 0.006], support))
        np.testing.assert_allclose(moved[0], np.asarray(polygon) + [0.0, 0.006])
        self.assertEqual((None, False), self.tracker._polygon(polygon, (lambda points: points + [0.04, 0.0], support)))

    def test_reliable_translation_beyond_previous_limit_is_used(self) -> None:
        matrix = np.float32([[1, 0, 100], [0, 1, 0]])
        target = cv2.warpAffine(self.image, matrix, (640, 480))
        expected = np.asarray(self.polygon) + [100 / 640, 0]
        np.testing.assert_allclose(self.project(target)[0], expected, atol=0.005)

    def test_zone_physically_leaving_frame_is_recognized(self) -> None:
        polygon = np.asarray([[0.90, 0.60], [0.99, 0.60], [0.99, 0.80], [0.90, 0.80]])
        self.assertEqual((None, True), self.tracker._polygon(polygon.tolist(), (lambda p: p + [0.03, 0], polygon)))

    def test_automatic_projection_can_be_smaller_than_drawing_limit(self) -> None:
        polygon = np.asarray([[.2, .3], [.301, .3], [.301, .35], [.2, .35]])
        result, outside = self.tracker._polygon(polygon.tolist(), (lambda p: p * 0.98, polygon))
        self.assertFalse(outside)
        np.testing.assert_allclose(result, polygon * 0.98)

    def test_no_shared_features_is_rejected(self) -> None:
        self.assertEqual((None, False), self.project(np.zeros_like(self.image)))
