import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/export_rtmdet_person.py"
spec = importlib.util.spec_from_file_location("export_rtmdet_person", SCRIPT)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


@unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
                     "ONNX export verification requires onnx and onnxruntime")
class RtmdetExportTests(unittest.TestCase):
    @staticmethod
    def write_model(path, opset=11, size=32, labels=True):
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        dets = np.array([[[1, 2, 3, 4, .9], [5, 6, 7, 8, .99],
                          [9, 10, 11, 12, .8], [0, 0, 0, 0, 0]]], dtype=np.float32)
        classes = np.array([[0, 24, 0, -1]], dtype=np.int64)
        output = [helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, 4, 5])]
        constants = [numpy_helper.from_array(dets, "dets")]
        if labels:
            output.append(helper.make_tensor_value_info("labels", TensorProto.INT64, [1, 4]))
            constants.append(numpy_helper.from_array(classes, "labels"))
        graph = helper.make_graph([], "rtmdet_fixture", [helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, 3, size, size])], output, initializer=constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
        model.ir_version = 8
        onnx.save(model, str(path))
        return dets

    def test_person_filter_preserves_coordinates_and_only_masks_other_classes(self):
        import onnxruntime as ort

        for opset in (11, 13):
            with self.subTest(opset=opset), TemporaryDirectory() as directory:
                root = Path(directory)
                expected = self.write_model(root / "source.onnx", opset)
                exporter.prepare_person_only(root / "source.onnx", root / "person.onnx", 32)
                session = ort.InferenceSession(str(root / "person.onnx"), providers=["CPUExecutionProvider"])
                result = session.run(None, {"input": np.zeros((1, 3, 32, 32), dtype=np.float32)})[0]
                np.testing.assert_allclose(result[:, :, :4], expected[:, :, :4])
                np.testing.assert_allclose(result[0, :, 4], [.9, 0, .8, 0])

    def test_model_without_class_labels_is_not_silently_treated_as_person_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_model(root / "source.onnx", labels=False)
            with self.assertRaisesRegex(ValueError, "dets and labels"):
                exporter.prepare_person_only(root / "source.onnx", root / "person.onnx", 32)

    def test_input_size_mismatch_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_model(root / "source.onnx", size=64)
            with self.assertRaisesRegex(ValueError, "Expected one float32 input"):
                exporter.prepare_person_only(root / "source.onnx", root / "person.onnx", 32)

    def test_cli_refuses_to_overwrite_an_existing_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "person.onnx"
            destination.write_bytes(b"existing model")
            with patch("sys.argv", [str(SCRIPT), "--source-onnx", str(root / "source.onnx"),
                                    "--output", str(destination)]):
                self.assertEqual(1, exporter.main())
            self.assertEqual(b"existing model", destination.read_bytes())

    def test_failed_validation_does_not_publish_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_model(root / "source.onnx", size=64)
            with patch("sys.argv", [str(SCRIPT), "--source-onnx", str(root / "source.onnx"),
                                    "--output", str(root / "person.onnx"), "--size", "32"]):
                self.assertEqual(1, exporter.main())
            self.assertFalse((root / "person.onnx").exists())
            self.assertEqual(["source.onnx"], sorted(p.name for p in root.iterdir()))


if __name__ == "__main__":
    unittest.main()
