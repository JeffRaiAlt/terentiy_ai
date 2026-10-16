"""Сохранить диагностические кадры ошибочных детекций person-detect."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
SCORE_DIRECTORY = SCRIPT_DIRECTORY.parent
REPOSITORY_DIRECTORY = SCORE_DIRECTORY.parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--max-frames", type=int, default=50)
    return parser.parse_args()


def load_scorer() -> Any:
    path = SCRIPT_DIRECTORY / "scorer.py"
    spec = importlib.util.spec_from_file_location("person_detect_scorer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matching_iou(scorer: Any, ground_truth: list[tuple[float, float, float, float]], predicted: list[tuple[float, float, float, float]]) -> float:
    return max((scorer.iou(left, right) for left in ground_truth for right in predicted), default=0.0)


def main() -> int:
    args = arguments()
    if args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    run_directory = args.run.resolve()
    metadata = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    clip = next((item for item in metadata["clips"] if item["clip_id"] == args.clip_id), None)
    if clip is None:
        raise ValueError(f"clip_id absent from run: {args.clip_id}")
    scorer = load_scorer()
    actions = scorer.load_annotations(Path(clip["actions_file"]), args.clip_id, int(clip["n_frames"]))
    raw_path = clip.get("bbox_annotation_path")
    if not raw_path or not Path(raw_path).is_file():
        raise FileNotFoundError("IoU diagnostics require raw CVAT annotation JSON for this clip")
    ground_truth = scorer.load_cvat_boxes(Path(raw_path), int(clip["n_frames"]))
    score_config = json.loads(json.dumps({}))
    import tomllib
    with Path(metadata["score_config"]).open("rb") as stream:
        score_config = tomllib.load(stream)
    threshold = float(score_config.get("bbox", {}).get("iou_threshold", 0.4))
    video_path = Path(clip.get("video_path", ""))
    if not video_path.is_file():
        video_path = SCORE_DIRECTORY / "data" / clip["video_file"]
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    import cv2
    capture = cv2.VideoCapture(str(video_path))
    output = run_directory / "diagnostics" / args.clip_id
    output.mkdir(parents=True, exist_ok=True)
    saved = 0
    with (run_directory / "predictions.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            prediction = json.loads(line)
            if prediction["clip_id"] != args.clip_id:
                continue
            frame = int(prediction["frame_index"])
            expected = scorer.label_for_frame(frame, actions)["presence"]
            predicted = [tuple(float(value) for value in item["bbox_xyxy"]) for item in prediction["detections"]]
            actual = ground_truth.get(frame, [])
            reason = None
            if expected and not predicted:
                reason = "FN_presence"
            elif not expected and predicted:
                reason = "FP_presence"
            elif actual and predicted and matching_iou(scorer, actual, predicted) < threshold:
                reason = f"IoU_below_{threshold:g}"
            elif actual and not predicted:
                reason = "FN_bbox"
            if reason is None:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {frame}")
            for x1, y1, x2, y2 in actual:
                cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), (0, 220, 0), 2)
            for x1, y1, x2, y2 in predicted:
                cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), (0, 0, 255), 2)
            cv2.putText(image, reason, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(output / f"frame_{frame:06d}_{reason}.jpg"), image)
            saved += 1
            if saved >= args.max_frames:
                break
    capture.release()
    print(f"{output}\nSaved {saved} diagnostic frames. Green=GT, red=prediction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
