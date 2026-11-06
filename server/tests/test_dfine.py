from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from terentiy_server.config.settings import PersonModelConfig, ServerSettings
from terentiy_server.domain.types import PersonProvider
from terentiy_server.ml.providers import OnnxDFinePersonDetector, create_person_detector


@pytest.fixture
def detector(tmp_path):
    weights = tmp_path / "dfine.onnx"
    weights.touch()
    config = PersonModelConfig(PersonProvider.DFINE, weights, 0.25, 0.45, 640)
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="images", shape=[1, 3, 640, 640], type="tensor(float)"),
        SimpleNamespace(name="orig_target_sizes", shape=[1, 2], type="tensor(int64)"),
    ]
    session.get_outputs.return_value = [SimpleNamespace(name=name) for name in ("labels", "boxes", "scores")]
    session.get_providers.return_value = ["CPUExecutionProvider"]
    with patch("terentiy_server.ml.providers._prepare_onnx_cuda_runtime"), patch(
        "onnxruntime.InferenceSession", return_value=session,
    ) as factory:
        subject = create_person_detector(config, "cpu")
    return subject, session, factory


def test_letterbox_rgb_and_inverse_coordinates(detector):
    subject, session, factory = detector
    session.run.return_value = (
        np.array([[0, 2, 0, 0]]),
        np.array([[[64, 192, 576, 448], [64, 192, 576, 448], [0, 0, 640, 640], [0, 0, 640, 100]]]),
        np.array([[0.9, 0.99, 0.1, 0.8]]),
    )
    image = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)
    result = subject.detect(image)
    assert len(result) == 1  # other class, low confidence, and padding-only box rejected
    assert result[0].bbox_xyxy == pytest.approx((20, 10, 180, 90))
    feed = session.run.call_args.args[1]
    assert feed["images"].shape == (1, 3, 640, 640)
    assert feed["images"].dtype == np.float32
    assert feed["images"][0, :, 200, 10] == pytest.approx(np.array([30, 20, 10]) / 255)
    assert not feed["images"][0, :, 0, :].any()
    np.testing.assert_array_equal(feed["orig_target_sizes"], [[640, 640]])
    assert feed["orig_target_sizes"].dtype == np.int64
    assert factory.call_args.kwargs["providers"] == ["CPUExecutionProvider"]


def test_portrait_clipping_invalid_boxes_and_no_nms(detector):
    subject, session, _ = detector
    session.run.return_value = (
        np.zeros((1, 5), dtype=np.int64),
        np.array([[[0, -10, 640, 650], [160, 0, 480, 640], [float("nan"), 0, 400, 600], [300, 0, 200, 600], [160, 0, 480, 640]]]),
        np.array([[0.9, 0.8, 0.9, 0.9, float("nan")]]),
    )
    result = subject.detect(np.zeros((200, 100, 3), dtype=np.uint8))
    assert [item.bbox_xyxy for item in result] == [(0, 0, 100, 200)] * 2


def test_empty_outputs(detector):
    subject, session, _ = detector
    session.run.return_value = (np.empty((1, 0)), np.empty((1, 0, 4)), np.empty((1, 0)))
    assert subject.detect(np.zeros((100, 200, 3), dtype=np.uint8)) == []


def test_incompatible_export_is_rejected(detector):
    subject, session, _ = detector
    session.get_inputs.return_value = [SimpleNamespace(name="pixel_values")]
    with patch("terentiy_server.ml.providers._prepare_onnx_cuda_runtime"), patch(
        "onnxruntime.InferenceSession", return_value=session,
    ), pytest.raises(ValueError, match="official ONNX export"):
        OnnxDFinePersonDetector(subject.config, "cpu")


def test_config_accepts_dfine(tmp_path, monkeypatch):
    monkeypatch.setenv("TERENTIY_DATABASE_URL", "postgresql+psycopg://test:test@localhost/test")
    monkeypatch.setenv("TERENTIY_TOKEN_PEPPER", "test")
    monkeypatch.setenv("TERENTIY_PERSON_PROVIDER", "dfine")
    source = Path(__file__).resolve().parents[1] / "config" / "server.example.toml"
    target = tmp_path / "server.toml"
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    assert ServerSettings.from_file(target).ml.person.provider is PersonProvider.DFINE
