"""Сохранить наглядную диагностику уже выполненного прогона fall-detect.

Модель повторно не запускается: используются predictions.jsonl и исходное видео
из прогона. Для каждого кадра вокруг размеченного падения сохраняется JPEG и
сокращённая трасса правил в trace.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
SCORE_DIRECTORY = SCRIPT_DIRECTORY.parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Каталог прогона")
    parser.add_argument("--clip-id", required=True)
    parser.add_argument(
        "--radius",
        type=int,
        default=30,
        help="Число кадров до начала и после касания пола (по умолчанию 30)",
    )
    return parser.parse_args()


def video_path(video_file: str) -> Path:
    matches = list((SCORE_DIRECTORY / "data").glob(f"**/videos/**/{video_file}"))
    if not matches:
        raise FileNotFoundError(f"Видео не найдено в score/data: {video_file}")
    if len(matches) > 1:
        raise ValueError(f"Найдено несколько видео {video_file}: {matches}")
    return matches[0]


def compact_track(track: dict[str, Any]) -> dict[str, Any]:
    """Оставить в trace только значения правил, нужные для объяснения решения."""
    rules: dict[str, dict[str, Any]] = {}
    for rule in track.get("rule_results", []):
        rules[str(rule["rule"])] = {
            key: rule.get(key) for key in ("value", "threshold", "passed", "skip_reason")
        }
    return {
        key: track.get(key)
        for key in (
            "track_id",
            "status",
            "candidate_score",
            "confirmation_score",
            "confirmation_started_at",
            "confirmation_duration_seconds",
            "confirmation_required_duration_seconds",
            "confirmation_reset_reason",
            "confirmation_wait_reason",
        )
    } | {"rules": rules}


def put(image: Any, text: str, row: int, color: tuple[int, int, int]) -> None:
    import cv2

    cv2.putText(image, text, (12, 28 + row * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)


def main() -> int:
    args = arguments()
    if args.radius < 0:
        raise ValueError("--radius must not be negative")
    run_directory = args.run.resolve()
    metadata = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    clip = next((item for item in metadata["clips"] if item["clip_id"] == args.clip_id), None)
    if clip is None:
        raise ValueError(f"clip_id отсутствует в прогоне: {args.clip_id}")
    ground_truth = clip["ground_truth"]
    if not ground_truth.get("has_fall"):
        raise ValueError(f"{args.clip_id}: в разметке прогона нет падения")
    start = max(0, int(ground_truth["fall_start_frame"]) - args.radius)
    end = min(int(clip["n_frames"]) - 1, int(ground_truth["touch_floor_frame"]) + args.radius)
    predictions: dict[int, dict[str, Any]] = {}
    with (run_directory / "predictions.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            prediction = json.loads(line)
            if prediction["clip_id"] == args.clip_id:
                predictions[int(prediction["frame_index"])] = prediction
    if not predictions:
        raise ValueError(f"В predictions.jsonl нет кадров {args.clip_id}")

    import cv2

    source_video = video_path(str(clip["video_file"]))
    capture = cv2.VideoCapture(str(source_video))
    output = run_directory / "diagnostics" / args.clip_id
    output.mkdir(parents=True, exist_ok=True)
    trace: list[dict[str, Any]] = []
    for frame in range(start, end + 1):
        prediction = predictions.get(frame)
        if prediction is None:
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f"Невозможно прочитать кадр {frame} из {source_video}")
        markers: list[str] = []
        if frame == int(ground_truth["fall_start_frame"]):
            markers.append("GT: начало падения")
        if frame == int(ground_truth["touch_floor_frame"]):
            markers.append("GT: касание пола")
        if prediction["fall_detected"]:
            markers.append("ALARM")
        put(image, f"frame {frame} | {', '.join(markers) or 'контекст'}", 0, (0, 220, 255))
        put(image, f"model: {prediction['fall_status']} | candidate={prediction['candidate_score']:.2f} | confirmation={prediction['confirmation_score']:.2f}", 1, (0, 0, 255))
        for index, track in enumerate(prediction.get("track_reports", [])[:2], start=2):
            put(image, f"track {track['track_id']}: {track['status']}; reset={track.get('confirmation_reset_reason') or '-'}", index, (255, 255, 255))
        cv2.imwrite(str(output / f"frame_{frame:06d}.jpg"), image)
        trace.append(
            {
                "frame_index": frame,
                "ground_truth_markers": markers,
                "fall_detected": prediction["fall_detected"],
                "fall_status": prediction["fall_status"],
                "candidate_score": prediction["candidate_score"],
                "confirmation_score": prediction["confirmation_score"],
                "tracks": [compact_track(track) for track in prediction.get("track_reports", [])],
            }
        )
    capture.release()
    result = {
        "clip_id": args.clip_id,
        "source_video": str(source_video),
        "ground_truth": ground_truth,
        "window": {"start_frame": start, "end_frame": end, "radius": args.radius},
        "alarm_frames": clip.get("alarm_frames", []),
        "frames": trace,
    }
    (output / "trace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{output}\nSaved {len(trace)} frames and trace.json. Yellow=GT marker, red=model status.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
