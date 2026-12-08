"""Export official RTMDet-L weights to the server's person-only ONNX contract.

Checkpoint export requires MMDetection/MMDeploy in an export environment.
--source-onnx only requires numpy, onnx and onnxruntime and can prepare an
already exported MMDeploy model. No server configuration is modified.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


SERVER = Path(__file__).resolve().parents[1]
CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
    "rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth"
)


def require_modules(names: tuple[str, ...]) -> None:
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"Missing modules: {', '.join(missing)}. "
            "For .pth export use a separate MMDetection/MMDeploy export environment "
            "(Python 3.10); the server environment is not modified automatically. "
            "See server/scripts/README-rtmdet-export.md."
        )


def download_checkpoint(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="rtmdet-download-", dir=destination.parent) as directory:
        temporary = Path(directory) / "weights.pth"
        print(f"Downloading official RTMDet-L weights to {destination}", flush=True)
        with urlopen(CHECKPOINT_URL, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        temporary.replace(destination)


def export_checkpoint(checkpoint: Path, output_directory: Path, model_config: Path | None, size: int) -> Path:
    import mmdet
    import numpy as np
    from mmdeploy.apis import torch2onnx
    from mmengine import Config

    if model_config is None:
        package = Path(mmdet.__file__).resolve().parent
        candidates = [base / "configs/rtmdet/rtmdet_l_8xb32-300e_coco.py"
                      for base in (package / ".mim", package.parent)]
        model_config = next((path for path in candidates if path.is_file()), None)
        if model_config is None:
            raise RuntimeError("RTMDet-L config not found in mmdet. Pass --model-config PATH from MMDetection.")
    config = Config.fromfile(str(model_config.resolve()))
    preprocessing = config.model.get("data_preprocessor", {})
    if (list(preprocessing.get("mean", [])) != [103.53, 116.28, 123.675]
            or list(preprocessing.get("std", [])) != [57.375, 57.12, 58.395]
            or preprocessing.get("bgr_to_rgb", False)):
        raise ValueError("Model preprocessing differs from the server's RTMDet BGR/mean/std contract.")
    deploy = Config(dict(
        onnx_config=dict(type="onnx", export_params=True, keep_initializers_as_inputs=False,
                         opset_version=11, save_file="end2end.onnx", input_names=["input"],
                         output_names=["dets", "labels"], input_shape=[size, size], optimize=False),
        backend_config=dict(type="onnxruntime"),
        codebase_config=dict(type="mmdet", task="ObjectDetection", model_type="end2end",
                             post_processing=dict(score_threshold=0.01, confidence_threshold=0.005,
                                                  iou_threshold=0.45, max_output_boxes_per_class=200,
                                                  pre_top_k=5000, keep_top_k=300, background_label_id=-1)),
    ))
    print(f"Exporting {checkpoint.name} on CPU at {size}x{size}...", flush=True)
    torch2onnx(np.zeros((size, size, 3), dtype=np.uint8), str(output_directory), "end2end.onnx",
               deploy, config, str(checkpoint.resolve()), device="cpu")
    return output_directory / "end2end.onnx"


def prepare_person_only(source: Path, destination: Path, size: int) -> None:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(source))
    outputs = {output.name: output for output in model.graph.output}
    if not {"dets", "labels"} <= outputs.keys():
        raise ValueError(f"Expected MMDeploy outputs dets and labels; found {list(outputs)}")
    if outputs["dets"].type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("Expected float32 dets; export a float32 model.")
    if outputs["labels"].type.tensor_type.elem_type != TensorProto.INT64:
        raise ValueError("Expected int64 class labels.")
    opset = next(item.version for item in model.opset_import if item.domain in ("", "ai.onnx"))
    if opset < 11:
        raise ValueError("Use ONNX opset >= 11.")
    prefix = "terentiy_person_"
    existing = {name for node in model.graph.node for name in (*node.input, *node.output)}
    if any(name.startswith(prefix) for name in existing):
        raise ValueError("The source already contains a Terentiy person filter.")

    def constant(name: str, values) -> str:
        name = prefix + name
        model.graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype=np.int64), name))
        return name

    zero = constant("class_zero", 0)
    coords = constant("coord_indices", [0, 1, 2, 3])
    score = constant("score_index", [4])
    mask, mask_float, column, boxes, scores, filtered, output = [
        prefix + name for name in ("mask", "mask_float", "mask_column", "boxes", "scores", "scores_only", "dets")]
    nodes = [helper.make_node("Equal", ["labels", zero], [mask]),
             helper.make_node("Cast", [mask], [mask_float], to=TensorProto.FLOAT)]
    nodes.append(helper.make_node("Unsqueeze", [mask_float, constant("axes", [2])], [column])
                 if opset >= 13 else helper.make_node("Unsqueeze", [mask_float], [column], axes=[2]))
    nodes.extend([helper.make_node("Gather", ["dets", coords], [boxes], axis=2),
                  helper.make_node("Gather", ["dets", score], [scores], axis=2),
                  helper.make_node("Mul", [scores, column], [filtered]),
                  helper.make_node("Concat", [boxes, filtered], [output], axis=2)])
    model.graph.node.extend(nodes)
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, [1, None, 5]))
    helper.set_model_props(model, {**{p.key: p.value for p in model.metadata_props},
                                   "terentiy.class_id": "0", "terentiy.input_size": str(size),
                                   "terentiy.preprocessing": "BGR letterbox=114; mean=103.53,116.28,123.675; std=57.375,57.12,58.395"})
    onnx.checker.check_model(model)
    onnx.save(model, str(destination))
    print("Checking ONNX Runtime input/output contract...", flush=True)
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)" or inputs[0].shape != [1, 3, size, size]:
        raise ValueError(f"Expected one float32 input [1,3,{size},{size}], found {[(i.shape, i.type) for i in inputs]}")
    result = session.run(None, {inputs[0].name: np.zeros((1, 3, size, size), dtype=np.float32)})
    if len(result) != 1 or result[0].ndim != 3 or result[0].shape[0] != 1 or result[0].shape[2] != 5:
        raise ValueError(f"Expected output [1,N,5], found {[r.shape for r in result]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source-onnx", type=Path, help="Prepare an existing MMDeploy ONNX instead of exporting .pth")
    inputs.add_argument("--checkpoint", type=Path, help="Official RTMDet-L checkpoint; defaults to server/models/rtmdet-l.pth")
    parser.add_argument("--download", action="store_true", help="Download the official L checkpoint if missing")
    parser.add_argument("--model-config", type=Path, help="Optional MMDetection model config matching the checkpoint")
    parser.add_argument("--output", type=Path, default=SERVER / "models/rtmdet-l-person.onnx")
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()
    if args.size <= 0 or args.size % 32:
        parser.error("--size must be positive and divisible by 32")
    if args.source_onnx and (args.download or args.model_config):
        parser.error("--source-onnx cannot be combined with --download or --model-config")
    destination = args.output.resolve()
    try:
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}; choose another --output")
        names = ("numpy", "onnx", "onnxruntime")
        require_modules(names if args.source_onnx else names + ("torch", "mmdet", "mmcv", "mmengine", "mmdeploy"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="rtmdet-export-", dir=destination.parent) as directory:
            work = Path(directory)
            source = args.source_onnx
            if source is None:
                checkpoint = args.checkpoint or SERVER / "models/rtmdet-l.pth"
                if not checkpoint.is_file() and args.download:
                    download_checkpoint(checkpoint)
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Use --download or --checkpoint PATH")
                source = export_checkpoint(checkpoint, work, args.model_config, args.size)
            prepared = work / "person.onnx"
            prepare_person_only(source, prepared, args.size)
            prepared.replace(destination)
        print(f"Ready: {destination}")
        print(f'Use provider="rtmdet", weights="{destination.as_posix()}", image_size={args.size}')
        print("Check a real frame before switching the worker; zero-input validation only checks the format.")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
