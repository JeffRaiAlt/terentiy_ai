"""Export an official D-FINE checkpoint to the worker's ONNX contract.

Requires a checkout of https://github.com/Peterande/D-FINE and its import
dependencies. Only export needs PyTorch/D-FINE; inference uses ml-onnx.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=("n", "s", "m", "l", "x"), default="m")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))

    import torch
    import onnx
    from src.core import YAMLConfig

    torch.set_num_threads(4)
    config = YAMLConfig(str(args.source / "configs" / "dfine" / f"dfine_hgnetv2_{args.size}_coco.yml"))
    config.yaml_cfg["HGNetv2"]["pretrained"] = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    config.model.load_state_dict(state)

    class DeploymentModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = config.model.deploy()
            self.postprocessor = config.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.postprocessor(self.model(images), orig_target_sizes)

    model = DeploymentModel().eval()
    images = torch.zeros(1, 3, 640, 640)
    sizes = torch.tensor([[640, 640]], dtype=torch.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model, (images, sizes), str(args.output),
            input_names=["images", "orig_target_sizes"],
            output_names=["labels", "boxes", "scores"],
            opset_version=16, dynamo=False,
        )
    onnx.checker.check_model(str(args.output))
    print(f"Validated D-FINE ONNX: {args.output.resolve()}")


if __name__ == "__main__":
    main()
