from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from terentiy.edge.ml import FrameInput, ModelMlAdapter
from terentiy.ml.model import (
    PersonDetectionModel,
    RawPersonDetection,
    UltralyticsYoloPersonDetectionModel,
    select_inference_device,
)


class FakeTensor:
    """Минимальный tensor-подобный объект для теста без PyTorch."""

    def __init__(self, value: object) -> None:
        self._value = value

    def detach(self) -> "FakeTensor":
        """Имитировать отделение tensor от графа вычислений."""
        return self

    def cpu(self) -> "FakeTensor":
        """Имитировать перенос результата на CPU."""
        return self

    def tolist(self) -> object:
        """Вернуть обычный список, как это делает PyTorch tensor."""
        return self._value


class FakeBoxes:
    """Тестовый набор одной рамки человека."""

    xyxy = FakeTensor([[10.0, 20.0, 100.0, 200.0]])
    conf = FakeTensor([0.91])


class FakeResult:
    """Тестовый результат, повторяющий используемую часть Ultralytics API."""

    boxes = FakeBoxes()


class FakeYolo:
    """Подмена YOLO, фиксирующая аргументы вызова predict."""

    last_predict_arguments: dict[str, object] = {}

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def predict(self, **arguments: object) -> list[FakeResult]:
        """Запомнить настройки и вернуть одну детекцию человека."""
        self.__class__.last_predict_arguments = arguments
        return [FakeResult()]


class TwoPeopleModel(PersonDetectionModel):
    """Детерминированная модель для проверки контракта без OpenCV."""

    @property
    def ready(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "two-people-test-model"

    @property
    def version(self) -> str:
        return "1.0"

    def predict(self, image: object) -> list[RawPersonDetection]:
        del image
        return [
            RawPersonDetection((0, 0, 10, 20), 0.8),
            RawPersonDetection((20, 0, 30, 20), 0.7),
        ]


class MlContractTest(unittest.TestCase):
    """Проверки ответов «есть ли человек» и «сколько людей»."""

    def test_adapter_reports_presence_and_person_count(self) -> None:
        adapter = ModelMlAdapter(TwoPeopleModel())
        result = adapter.detect(FrameInput(
            camera_id="camera-1", captured_at=datetime.now(timezone.utc), image=object()
        ))

        self.assertTrue(result.success)
        self.assertTrue(result.person_present)
        self.assertEqual(2, result.person_count)
        self.assertEqual("two-people-test-model", result.model_name)
        self.assertGreaterEqual(result.inference_time_ms, 0)

    def test_yolo_requests_only_person_class_and_maps_boxes(self) -> None:
        """Проверить фильтр person и преобразование результата без загрузки весов."""
        import types

        fake_module = types.ModuleType("ultralytics")
        fake_module.YOLO = FakeYolo  # type: ignore[attr-defined]
        with patch.dict("sys.modules", {"ultralytics": fake_module}):
            model = UltralyticsYoloPersonDetectionModel(
                weights="test-yolo.pt", confidence_threshold=0.4,
                iou_threshold=0.5, image_size=320, device="cpu",
            )

        self.assertTrue(model.ready)
        detections = model.predict(FakeImage())

        self.assertEqual([0], FakeYolo.last_predict_arguments["classes"])
        self.assertEqual(0.4, FakeYolo.last_predict_arguments["conf"])
        self.assertEqual(0.5, FakeYolo.last_predict_arguments["iou"])
        self.assertEqual(320, FakeYolo.last_predict_arguments["imgsz"])
        self.assertEqual([RawPersonDetection((10.0, 20.0, 100.0, 200.0), 0.91)], detections)

    def test_auto_device_uses_cuda_when_available_and_cpu_otherwise(self) -> None:
        """Проверить автоматический выбор устройства текущей сборкой PyTorch."""
        import torch

        expected = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.assertEqual(expected, select_inference_device("auto"))
        self.assertEqual("cpu", select_inference_device("cpu"))
        self.assertEqual("cuda:1", select_inference_device("cuda:1"))


class FakeImage:
    """OpenCV-подобное изображение, достаточное для проверки входного контракта."""

    shape = (480, 640, 3)


if __name__ == "__main__":
    unittest.main()
