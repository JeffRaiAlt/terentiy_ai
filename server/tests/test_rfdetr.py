from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys

import numpy as np
import pytest

from terentiy_server.config.settings import PersonModelConfig, ServerSettings
from terentiy_server.domain.types import PersonProvider
from terentiy_server.ml.providers import RFDetrLargePersonDetector, create_person_detector


@pytest.fixture
def detector(tmp_path):
    weights = tmp_path / "rf-detr-large-2026.pth"
    weights.touch()
    config = PersonModelConfig(PersonProvider.RFDETR_LARGE, weights, 0.25, 0.45, 704)
    model = Mock()
    constructor = Mock(return_value=model)
    with patch.dict(sys.modules, {"rfdetr": SimpleNamespace(RFDETRLarge=constructor)}):
        subject = create_person_detector(config, "cpu")
    return subject, model, constructor


def test_factory_uses_large_local_weights_and_resolution(detector):
    subject, model, constructor = detector
    constructor.assert_called_once_with(pretrain_weights=str(subject.config.weights), device="cpu", resolution=704)
    model.inference.assert_called_once_with(compile=False, inplace=True)
    assert subject.name == "rfdetr-large-person"


def test_rgb_person_category_and_original_coordinates(detector):
    subject, model, _ = detector
    model.predict.return_value = SimpleNamespace(
        xyxy=np.array([[10, 20, 90, 80], [1, 1, 50, 50], [0, 0, 80, 80]]),
        class_id=np.array([1, 0, 1]), confidence=np.array([0.9, 0.99, 0.1]),
    )
    image = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)
    result = subject.detect(image)
    assert [item.bbox_xyxy for item in result] == [(10, 20, 90, 80)]
    assert result[0].confidence == 0.9
    passed = model.predict.call_args.args[0]
    np.testing.assert_array_equal(passed[0, 0], [30, 20, 10])
    assert passed.flags.c_contiguous
    model.predict.assert_called_once()
    assert model.predict.call_args.kwargs == {"threshold": 0.25, "include_source_image": False}


def test_invalid_boxes_clipping_and_no_nms(detector):
    subject, model, _ = detector
    model.predict.return_value = SimpleNamespace(
        xyxy=np.array([[-10, -20, 300, 150], [0, 0, 200, 100], [float("nan"), 1, 50, 50], [20, 20, 10, 30], [0, 0, 50, 50]]),
        class_id=np.ones(5), confidence=np.array([0.9, 0.8, 0.9, 0.9, float("nan")]),
    )
    assert [item.bbox_xyxy for item in subject.detect(np.zeros((100, 200, 3), dtype=np.uint8))] == [(0, 0, 200, 100)] * 2


def test_empty_result(detector):
    subject, model, _ = detector
    model.predict.return_value = SimpleNamespace(xyxy=np.empty((0, 4)), class_id=np.empty(0), confidence=np.empty(0))
    assert subject.detect(np.zeros((100, 200, 3), dtype=np.uint8)) == []


def test_wrong_resolution_rejected(detector):
    subject, _, _ = detector
    from dataclasses import replace
    with pytest.raises(ValueError, match="multiple of 32"):
        RFDetrLargePersonDetector(replace(subject.config, image_size=641), "cpu")


def test_missing_weights_fail_before_sdk_import(tmp_path):
    config = PersonModelConfig(PersonProvider.RFDETR_LARGE, tmp_path / "missing.pth", 0.25, 0.45, 704)
    with pytest.raises(RuntimeError, match="weights were not found"):
        create_person_detector(config, "cpu")


def test_config_accepts_large_and_704_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TERENTIY_DATABASE_URL", "postgresql+psycopg://test:test@localhost/test")
    monkeypatch.setenv("TERENTIY_TOKEN_PEPPER", "test")
    monkeypatch.setenv("TERENTIY_PERSON_PROVIDER", "rfdetr_large")
    monkeypatch.setenv("TERENTIY_PERSON_IMAGE_SIZE", "704")
    source = Path(__file__).resolve().parents[1] / "config/server.example.toml"
    target = tmp_path / "server.toml"
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    config = ServerSettings.from_file(target)
    assert config.ml.person.provider is PersonProvider.RFDETR_LARGE
    assert config.ml.person.image_size == 704
