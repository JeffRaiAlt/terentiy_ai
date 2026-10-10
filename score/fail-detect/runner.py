"""Покадрово прогнать production-детекцию падения на наборе MP4."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_DIRECTORY = SCRIPT_DIRECTORY.parent.parent
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "server" / "src"))

from terentiy_server.application.services import MlWorkItem  # noqa: E402
from terentiy_server.config.settings import ServerSettings  # noqa: E402
from terentiy_server.ml.analyzer import ServerFrameAnalyzer  # noqa: E402


SCENARIO_FIELDS = ("lighting", "pose", "distance", "occlusion", "distractors", "people", "room")
BOOLEAN_VALUES = {"true": True, "false": False}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--clip-set", type=Path, required=True)
    parser.add_argument("--run-id")
    return parser.parse_args()


def resolve_path(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_clip_ids(path: Path) -> list[str]:
    clip_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    clip_ids = [item for item in clip_ids if item and not item.startswith("#")]
    if not clip_ids or len(clip_ids) != len(set(clip_ids)):
        raise ValueError(f"Clip set must contain unique clip_id values: {path}")
    return clip_ids


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"clip_id", "video_file", "fps", "n_frames", *SCENARIO_FIELDS}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must have header: {','.join(sorted(required))}")
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        clip_id = str(row.get("clip_id", "")).strip()
        if not clip_id or clip_id in result:
            raise ValueError(f"Manifest contains missing or duplicate clip_id: {clip_id!r}")
        try:
            if float(row["fps"]) <= 0 or int(row["n_frames"]) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid fps/n_frames for clip_id={clip_id}") from error
        result[clip_id] = row
    return result


def load_annotations(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"clip_id", "has_fall", "touch_floor_frame", "comment"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Annotations must have header: {','.join(sorted(required))}")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        clip_id = str(row.get("clip_id", "")).strip()
        value = str(row.get("has_fall", "")).strip().lower()
        if not clip_id or clip_id in result or value not in BOOLEAN_VALUES:
            raise ValueError(f"Invalid annotation row for clip_id={clip_id!r}; has_fall must be true/false")
        frame_text = str(row.get("touch_floor_frame", "")).strip()
        if BOOLEAN_VALUES[value]:
            try:
                frame = int(frame_text)
                if frame < 0:
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"Positive clip {clip_id} needs non-negative touch_floor_frame") from error
        elif frame_text:
            raise ValueError(f"Negative clip {clip_id} must have empty touch_floor_frame")
        else:
            frame = None
        result[clip_id] = {"has_fall": BOOLEAN_VALUES[value], "touch_floor_frame": frame, "comment": row.get("comment", "")}
    return result


def print_inference_runtime(analyzer: ServerFrameAnalyzer) -> None:
    """Вывести устройство, фактически выбранное созданными ML-провайдерами."""
    requested_device = analyzer.config.device
    person_model = getattr(analyzer, "_person_model")
    session = getattr(person_model, "session", None)
    if session is not None and hasattr(session, "get_providers"):
        providers = session.get_providers()
        active_provider = providers[0] if providers else "unknown"
        hardware = "GPU (CUDA)" if active_provider == "CUDAExecutionProvider" else "CPU"
        person_runtime = f"{hardware}; ONNX Runtime active={active_provider}"
    else:
        person_runtime = f"requested device={requested_device}"
    print(
        "[fail-detect] Inference runtime | "
        f"requested={requested_device} | person={person_runtime} | "
        f"pose_provider={analyzer.config.pose.provider.value}",
        file=sys.stderr,
        flush=True,
    )


def main() -> int:
    evaluation_started = perf_counter()
    arguments = parse_arguments()
    config_path, clip_set_path = arguments.config.resolve(), arguments.clip_set.resolve()
    data = load_toml(config_path)
    evaluation, output = data.get("evaluation"), data.get("output")
    if not isinstance(evaluation, dict) or not isinstance(output, dict):
        raise ValueError("score.toml requires [evaluation] and [output]")
    if evaluation.get("frame_selection") != "every_source_frame":
        raise ValueError("Only every_source_frame evaluation is supported")
    manifest_path = resolve_path(config_path, str(evaluation["manifest"]))
    annotations_path = resolve_path(config_path, str(evaluation["annotations_file"]))
    videos_directory = resolve_path(config_path, str(evaluation["videos_directory"]))
    server_config_path = resolve_path(config_path, str(evaluation["server_config"]))
    runs_directory = resolve_path(config_path, str(output["runs_directory"]))
    maximum_delay_frames = int(evaluation["max_detection_delay_frames"])
    fps_tolerance = float(data.get("validation", {}).get("fps_tolerance", 0.001))
    if maximum_delay_frames < 0 or fps_tolerance < 0:
        raise ValueError("Delay frames and FPS tolerance must be non-negative")
    clip_ids, manifest, annotations = load_clip_ids(clip_set_path), load_manifest(manifest_path), load_annotations(annotations_path)
    missing = [item for item in clip_ids if item not in manifest or item not in annotations]
    if missing:
        raise ValueError(f"clip_id absent from manifest or annotations: {', '.join(missing)}")

    run_id = arguments.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    run_directory = runs_directory / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV must be installed in the server environment") from error
    print(f"[fail-detect] Loading production models for {len(clip_ids)} clips...", file=sys.stderr, flush=True)
    analyzer = ServerFrameAnalyzer(ServerSettings.from_file(server_config_path).ml)
    print_inference_runtime(analyzer)
    predictions_path = run_directory / "predictions.jsonl"
    clips: list[dict[str, Any]] = []
    with predictions_path.open("w", encoding="utf-8", newline="\n") as sink:
        for clip_number, clip_id in enumerate(clip_ids, start=1):
            row, ground_truth = manifest[clip_id], annotations[clip_id]
            video_path = videos_directory / row["video_file"]
            if not video_path.is_file():
                raise FileNotFoundError(f"Video for {clip_id} not found: {video_path}")
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"Unable to open {video_path}")
            fps, frame_index, alarms = float(capture.get(cv2.CAP_PROP_FPS)), 0, []
            if fps <= 0 or abs(fps - float(row["fps"])) > fps_tolerance:
                capture.release()
                raise RuntimeError(f"FPS mismatch for {clip_id}: manifest={row['fps']}, video={fps}")
            started = perf_counter()
            print(
                f"[fail-detect] [{clip_number}/{len(clip_ids)}] Processing {row['video_file']} "
                f"({row['n_frames']} frames)...",
                file=sys.stderr,
                flush=True,
            )
            try:
                while True:
                    received, image = capture.read()
                    if not received or image is None:
                        break
                    encoded, jpeg = cv2.imencode(".jpg", image)
                    if not encoded:
                        raise RuntimeError(f"Cannot JPEG-encode {clip_id} frame {frame_index}")
                    time_seconds = frame_index / fps
                    item = MlWorkItem(
                        job_id=f"score-{clip_id}-{frame_index}", frame_id=f"{clip_id}-{frame_index}",
                        agent_id="fail-detect-evaluator", camera_id="source-video",
                        captured_at=datetime.fromtimestamp(time_seconds, tz=timezone.utc),
                        media_id=f"score-{clip_id}-{frame_index}", storage_key="", attempt=1,
                        source_video_name=row["video_file"], source_video_started_at_seconds=0.0,
                        source_video_ended_at_seconds=int(row["n_frames"]) / fps,
                        source_video_offset_seconds=time_seconds,
                    )
                    frame_started = perf_counter()
                    analysis, detected = analyzer.analyze(item, jpeg.tobytes())
                    fall = analysis["fall"]
                    if detected:
                        alarms.append(frame_index)
                    # ``track_reports`` содержит полную трассировку всех правил
                    # по каждому track, включая ``lying_position`` и выбранную
                    # им ветку. Плоские поля ниже остаются для scorer.py и
                    # быстрого анализа predictions.jsonl.
                    sink.write(json.dumps({
                        "schema_version": 2,
                        "clip_id": clip_id, "frame_index": frame_index, "source_time_seconds": time_seconds,
                        "fall_detected": bool(detected), "fall_status": str(fall["status"]),
                        "track_id": fall.get("track_id"), "candidate_score": fall.get("candidate_score"),
                        "confirmation_score": fall.get("confirmation_score"),
                        "track_reports": fall.get("track_reports", []),
                        "processing_time_ms": round((perf_counter() - frame_started) * 1000, 3),
                    }, ensure_ascii=False) + "\n")
                    frame_index += 1
            finally:
                capture.release()
            if frame_index != int(row["n_frames"]):
                raise RuntimeError(f"Frame count mismatch for {clip_id}: manifest={row['n_frames']}, decoded={frame_index}")
            duration_seconds = round(perf_counter() - started, 3)
            clips.append({
                "clip_id": clip_id, "video_file": row["video_file"], "video_sha256": sha256(video_path),
                "fps": fps, "n_frames": frame_index, "scenario": {key: row[key] for key in SCENARIO_FIELDS},
                "ground_truth": ground_truth, "alarm_frames": alarms,
                "duration_seconds": duration_seconds,
            })
            print(
                f"[fail-detect] [{clip_number}/{len(clip_ids)}] Completed {row['video_file']}: "
                f"{frame_index} frames in {duration_seconds:.3f} s; alarms={len(alarms)}.",
                file=sys.stderr,
                flush=True,
            )
    run = {
        "schema_version": 2, "prediction_schema_version": 2, "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "score_config": str(config_path), "score_config_sha256": sha256(config_path),
        "server_config": str(server_config_path), "server_config_sha256": sha256(server_config_path),
        "fall_rules_config": str(ServerSettings.from_file(server_config_path).ml.rules_path),
        "fall_rules_config_sha256": sha256(ServerSettings.from_file(server_config_path).ml.rules_path),
        "clip_set": str(clip_set_path), "clip_set_sha256": sha256(clip_set_path),
        "max_detection_delay_frames": maximum_delay_frames, "clips": clips,
    }
    (run_directory / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[fail-detect] Completed {len(clips)} clips in {perf_counter() - evaluation_started:.3f} s.",
        file=sys.stderr,
        flush=True,
    )
    print(run_directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
