"""Покадрово запустить production person detector на наборе MP4."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import sys
import tomllib
from typing import Any
from uuid import uuid4


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_DIRECTORY = SCRIPT_DIRECTORY.parent.parent
SERVER_SOURCE_DIRECTORY = REPOSITORY_DIRECTORY / "server" / "src"
sys.path.insert(0, str(SERVER_SOURCE_DIRECTORY))

from terentiy_server.config.settings import PersonModelConfig  # noqa: E402
from terentiy_server.domain.types import PersonProvider  # noqa: E402
from terentiy_server.ml.providers import create_person_detector  # noqa: E402

from evaluation_logging import configure_run_logger


SCENARIO_VALUES: dict[str, tuple[str, ...]] = {
    "lighting": ("artificial", "daylight", "mixed", "low_light", "backlit"),
    "pose": ("standing", "walking", "sitting", "crouching", "lying", "falling"),
    "distance": ("close", "medium", "far"),
    "occlusion": ("none", "partial", "heavy"),
    "distractors": (
        "none", "furniture", "reflection", "screen_or_poster", "animal",
        "other_person", "person_like_object",
    ),
    "people": ("zero", "one", "two", "three_plus"),
    "room": (
        "bedroom", "living_room", "kitchen", "bathroom", "hallway", "stairwell",
        "office", "outdoor", "other",
    ),
}
SCENARIO_MULTI_VALUE_FIELDS = frozenset({"pose", "distractors"})
ENVIRONMENT_VALUE_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?}$")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Путь к score.toml")
    parser.add_argument("--clip-set", type=Path, required=True, help="Файл с clip_id")
    parser.add_argument("--run-id", help="Необязательный идентификатор run")
    parser.add_argument("--run-path-file", type=Path, help="Write the completed run directory here for launchers; independent of library stdout")
    return parser.parse_args()


def resolve_path(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def expand_environment_values(value: Any) -> Any:
    """Раскрыть в снимке конфигурации ${NAME} и ${NAME:-default}."""
    if isinstance(value, dict):
        return {key: expand_environment_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_environment_values(item) for item in value]
    if not isinstance(value, str):
        return value
    match = ENVIRONMENT_VALUE_PATTERN.fullmatch(value)
    if match is None:
        return value
    name, default = match.groups()
    if name in os.environ:
        return os.environ[name]
    if default is not None:
        return default
    raise ValueError(f"Отсутствует обязательная переменная окружения: {name}")


def load_clip_ids(path: Path) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    clip_ids = [value for value in values if value and not value.startswith("#")]
    if not clip_ids:
        raise ValueError(f"Clip set is empty: {path}")
    if len(set(clip_ids)) != len(clip_ids):
        raise ValueError(f"Clip set contains duplicate clip_id values: {path}")
    return clip_ids


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # pose and room belong to the legacy schema; current CVAT manifests omit them.
    required = {"clip_id", "video_file", "fps", "n_frames", *(set(SCENARIO_VALUES) - {"pose", "room"})}
    if not rows or not rows[0] or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must have UTF-8 header: {','.join(sorted(required))}")
    for row in rows:
        for field in ("pose", "room"):
            row.setdefault(field, "")
        try:
            if float(row["fps"]) <= 0 or int(row["n_frames"]) <= 0:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(f"Manifest has invalid fps or n_frames: {row}") from error
        for field, allowed_values in SCENARIO_VALUES.items():
            value = str(row.get(field, "")).strip()
            if not value:
                continue
            values = value.split("|") if value else []
            if not values or any(not item or item not in allowed_values for item in values):
                raise ValueError(
                    f"Manifest has invalid {field} for clip_id={row['clip_id']}: {value!r}; "
                    f"allowed values: {', '.join(allowed_values)}"
                )
            if len(values) != len(set(values)):
                raise ValueError(f"Manifest has duplicate {field} value for clip_id={row['clip_id']}: {value!r}")
            if field not in SCENARIO_MULTI_VALUE_FIELDS and len(values) != 1:
                raise ValueError(f"Manifest field {field} accepts exactly one value for clip_id={row['clip_id']}")
            if field == "distractors" and "none" in values and len(values) != 1:
                raise ValueError(f"Manifest field distractors cannot combine none with other values for clip_id={row['clip_id']}")
    manifest = {str(row["clip_id"]).strip(): row for row in rows}
    if len(manifest) != len(rows):
        raise ValueError(f"Manifest contains duplicate clip_id values: {path}")
    return manifest


def index_videos(directory: Path) -> dict[str, Path]:
    videos: dict[str, Path] = {}
    for path in directory.rglob("*.mp4"):
        clip_id = path.stem
        if clip_id in videos:
            raise ValueError(f"Duplicate clip_id={clip_id!r} in video tree: {videos[clip_id]} and {path}")
        videos[clip_id] = path
    return videos


def index_annotations(directory: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    if not directory.is_dir():
        return result
    for path in directory.rglob("*.json"):
        if path.stem in result:
            raise ValueError(f"Duplicate annotation for clip_id={path.stem!r}: {result[path.stem]} and {path}")
        result[path.stem] = path
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_person_detector(server_config_path: Path) -> tuple[Any, dict[str, Any]]:
    data = expand_environment_values(load_toml(server_config_path))
    ml = data.get("ml")
    person = ml.get("person") if isinstance(ml, dict) else None
    if not isinstance(person, dict):
        raise ValueError(f"Missing [ml.person] in {server_config_path}")
    weights = resolve_path(server_config_path, str(person["weights"]))
    config = PersonModelConfig(
        provider=PersonProvider(str(person.get("provider", "ultralytics")).strip().lower()),
        weights=weights,
        confidence_threshold=float(person.get("confidence_threshold", 0.25)),
        iou_threshold=float(person.get("iou_threshold", 0.45)),
        image_size=int(person.get("image_size", 640)),
    )
    device = str(ml.get("device", "cpu"))
    detector = create_person_detector(config, device)
    metadata = {
        "provider": config.provider.value,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "confidence_threshold": config.confidence_threshold,
        "iou_threshold": config.iou_threshold,
        "image_size": config.image_size,
        "device": device,
        "detector_name": detector.name,
    }
    return detector, metadata


def inference_runtime(detector: Any, requested_device: str) -> dict[str, str]:
    session = getattr(detector, "session", None)
    providers = session.get_providers() if session is not None and hasattr(session, "get_providers") else []
    device = str(getattr(detector, "device", "unknown"))
    active = providers[0] if providers else f"PyTorch ({device})"
    hardware = ("GPU (CUDA)" if active == "CUDAExecutionProvider" or (not providers and device.startswith("cuda"))
                else "GPU (MPS)" if not providers and device == "mps"
                else "CPU" if active == "CPUExecutionProvider" or device == "cpu" else "unknown")
    return {"requested_device": requested_device, "active_provider": active, "hardware": hardware}


def git_commit() -> str | None:
    head = REPOSITORY_DIRECTORY / ".git" / "HEAD"
    if not head.is_file():
        return None
    value = head.read_text(encoding="utf-8").strip()
    if value.startswith("ref: "):
        reference = REPOSITORY_DIRECTORY / ".git" / value[5:]
        return reference.read_text(encoding="utf-8").strip() if reference.is_file() else None
    return value or None


def save_detection_image(
    cv2: Any, image: Any, detections: list[Any], target: Path, jpeg_quality: int
) -> None:
    """Сохранить копию кадра с рамками всех person detections."""
    rendered = image.copy()
    for number, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = (round(float(value)) for value in detection.bbox_xyxy)
        label = f"person #{number}: {detection.confidence:.2f}"
        cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            rendered,
            label,
            (x1, max(22, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), rendered, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]):
        raise RuntimeError(f"OpenCV failed to save detection image: {target}")


def main() -> int:
    arguments = parse_arguments()
    score_config_path, clip_set_path = arguments.config.resolve(), arguments.clip_set.resolve()
    score_data = load_toml(score_config_path)
    evaluation = score_data.get("evaluation")
    output = score_data.get("output")
    if not isinstance(evaluation, dict) or not isinstance(output, dict):
        raise ValueError("score.toml must contain [evaluation] and [output]")
    if evaluation.get("frame_selection") != "every_source_frame":
        raise ValueError("Only frame_selection = 'every_source_frame' is supported")
    source_configs = evaluation.get("sources")
    if not isinstance(source_configs, list) or not source_configs:
        raise ValueError("evaluation.sources must contain at least one source")
    manifest: dict[str, dict[str, str]] = {}
    video_paths: dict[str, Path] = {}
    actions_files: dict[str, Path] = {}
    bbox_annotation_paths: dict[str, Path] = {}
    for source in source_configs:
        if not isinstance(source, dict):
            raise ValueError("Each evaluation source must be a TOML table")
        manifest_path = resolve_path(score_config_path, str(source["manifest"]))
        actions_file = resolve_path(score_config_path, str(source["actions_file"]))
        videos_directory = resolve_path(score_config_path, str(source["videos_directory"]))
        if not actions_file.is_file() or not videos_directory.is_dir():
            raise FileNotFoundError(f"Invalid evaluation source: {source}")
        for clip_id, row in load_manifest(manifest_path).items():
            if clip_id in manifest:
                raise ValueError(f"Duplicate clip_id in manifests: {clip_id}")
            manifest[clip_id] = row
            actions_files[clip_id] = actions_file
        for clip_id, path in index_videos(videos_directory).items():
            if clip_id in video_paths:
                raise ValueError(f"Duplicate clip_id in video sources: {clip_id}")
            video_paths[clip_id] = path
        annotations_value = source.get("annotations_directory")
        if annotations_value is not None:
            annotations_directory = resolve_path(score_config_path, str(annotations_value))
            for clip_id, path in index_annotations(annotations_directory).items():
                if clip_id in bbox_annotation_paths:
                    raise ValueError(f"Duplicate bbox annotation for clip_id={clip_id}")
                bbox_annotation_paths[clip_id] = path
    runs_directory = resolve_path(score_config_path, str(output["runs_directory"]))
    artifacts = score_data.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("[artifacts] must be a TOML table")
    save_detection_frames = artifacts.get("save_detection_frames", False)
    if not isinstance(save_detection_frames, bool):
        raise ValueError("artifacts.save_detection_frames must be true or false")
    jpeg_quality = int(artifacts.get("jpeg_quality", 90))
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("artifacts.jpeg_quality must be between 1 and 100")
    validation = score_data.get("validation", {})
    if not isinstance(validation, dict):
        raise ValueError("[validation] must be a TOML table")
    fps_tolerance = float(validation.get("fps_tolerance", 0.001))
    if fps_tolerance < 0:
        raise ValueError("validation.fps_tolerance must be non-negative")
    server_config_path = score_config_path.parent / "server.toml"
    clip_ids = load_clip_ids(clip_set_path)
    unknown = [clip_id for clip_id in clip_ids if clip_id not in manifest]
    if unknown:
        raise ValueError(f"Clip set contains IDs absent from manifest: {', '.join(unknown)}")

    run_id = arguments.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    run_directory = runs_directory / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    logger = configure_run_logger(run_directory)
    logger.info("Evaluation run started | run_id=%s | clips=%s", run_id, ", ".join(clip_ids))
    logger.info("Configuration | score=%s | server=%s | clip_set=%s", score_config_path, server_config_path, clip_set_path)
    logger.info("Artifacts | save_detection_frames=%s | jpeg_quality=%s", save_detection_frames, jpeg_quality)

    try:
        detector, detector_metadata = load_person_detector(server_config_path)
        runtime = inference_runtime(detector, str(detector_metadata["device"]))
        detector_metadata["active_provider"] = runtime["active_provider"]
        logger.info(
            "Person detector loaded | provider=%s | name=%s | requested_device=%s | active_provider=%s | threshold=%s",
            detector_metadata["provider"],
            detector_metadata["detector_name"],
            detector_metadata["device"],
            runtime["active_provider"],
            detector_metadata["confidence_threshold"],
        )
        print(
            "[person-detect] Inference runtime | "
            f"requested={runtime['requested_device']} | person={runtime['hardware']}; "
            f"active={runtime['active_provider']}",
            file=sys.stderr,
            flush=True,
        )
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("Evaluation requires OpenCV from server ML environment") from error

        clips: list[dict[str, Any]] = []
        saved_detection_frames = 0
        prediction_path = run_directory / "predictions.jsonl"
        with prediction_path.open("w", encoding="utf-8", newline="\n") as sink:
            for clip_number, clip_id in enumerate(clip_ids, start=1):
                clip_started = perf_counter()
                logger.info("Clip started | clip_id=%s", clip_id)
                row = manifest[clip_id]
                video_path = video_paths.get(clip_id)
                if video_path is None:
                    raise FileNotFoundError(f"Video for clip_id={clip_id} was not found in configured sources")
                if not video_path.is_file():
                    raise FileNotFoundError(f"Video for clip_id={clip_id} was not found: {video_path}")
                capture = cv2.VideoCapture(str(video_path))
                if not capture.isOpened():
                    capture.release()
                    raise RuntimeError(f"Unable to open video: {video_path}")
                fps, frame_index = float(capture.get(cv2.CAP_PROP_FPS)), 0
                if fps <= 0:
                    capture.release()
                    raise RuntimeError(f"Video has no valid FPS: {video_path}")
                expected_fps, expected_n_frames = float(row["fps"]), int(row["n_frames"])
                if abs(fps - expected_fps) > fps_tolerance:
                    capture.release()
                    raise RuntimeError(
                        f"Manifest FPS differs from video for clip_id={clip_id}: "
                        f"expected={expected_fps}, actual={fps}, tolerance={fps_tolerance}"
                    )
                logger.info("Clip metadata validated | clip_id=%s | fps=%s | n_frames=%s", clip_id, fps, expected_n_frames)
                saved_detection_frames_for_clip = 0
                clips.append({
                    "clip_id": clip_id,
                    "video_file": video_path.relative_to(REPOSITORY_DIRECTORY / "score" / "data").as_posix(),
                    "video_sha256": sha256(video_path),
                    "actions_file": str(actions_files[clip_id]),
                    "bbox_annotation_path": str(bbox_annotation_paths[clip_id]) if clip_id in bbox_annotation_paths else None,
                    "fps": fps,
                    "n_frames": expected_n_frames,
                    "scenario": {field: row[field] for field in SCENARIO_VALUES},
                    "saved_detection_frames": saved_detection_frames_for_clip,
                })
                try:
                    while True:
                        received, image = capture.read()
                        if not received or image is None:
                            break
                        started = perf_counter()
                        detections = detector.detect(image)
                        detection_image = None
                        if save_detection_frames and detections:
                            detection_image = Path("detections") / clip_id / f"frame_{frame_index:06d}.jpg"
                            save_detection_image(
                                cv2,
                                image,
                                detections,
                                run_directory / detection_image,
                                jpeg_quality,
                            )
                            saved_detection_frames += 1
                            saved_detection_frames_for_clip += 1
                        sink.write(json.dumps({
                            "clip_id": clip_id,
                            "frame_index": frame_index,
                            "source_time_seconds": frame_index / fps,
                            "person_detected": bool(detections),
                            "person_count": len(detections),
                            "detection_image": detection_image.as_posix() if detection_image else None,
                            "detections": [
                                {"bbox_xyxy": list(item.bbox_xyxy), "confidence": item.confidence}
                                for item in detections
                            ],
                            "processing_time_ms": round((perf_counter() - started) * 1000, 3),
                        }, ensure_ascii=False) + "\n")
                        frame_index += 1
                finally:
                    capture.release()
                if frame_index != expected_n_frames:
                    raise RuntimeError(
                        f"Manifest n_frames differs from decoded video for clip_id={clip_id}: "
                        f"expected={expected_n_frames}, actual={frame_index}"
                    )
                clips[-1]["saved_detection_frames"] = saved_detection_frames_for_clip
                logger.info(
                    "Clip completed | clip_id=%s | frames=%s | saved_detection_frames=%s | duration_ms=%.3f",
                    clip_id,
                    frame_index,
                    saved_detection_frames_for_clip,
                    (perf_counter() - clip_started) * 1000,
                )
                print(
                    f"[person-detect] [{clip_number}/{len(clip_ids)}] {clip_id} | обработан | "
                    f"{(perf_counter() - clip_started):.3f} с",
                    file=sys.stderr,
                    flush=True,
                )

        run_metadata = {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "git_commit": git_commit(),
            "score_config": str(score_config_path),
            "score_config_sha256": sha256(score_config_path),
            "server_config": str(server_config_path),
            "server_config_sha256": sha256(server_config_path),
            "clip_set": str(clip_set_path),
            "clip_set_sha256": sha256(clip_set_path),
            "detector": detector_metadata,
            "scenario_taxonomy": SCENARIO_VALUES,
            "artifacts": {
                "save_detection_frames": save_detection_frames,
                "jpeg_quality": jpeg_quality,
                "saved_detection_frames": saved_detection_frames,
            },
            "clips": clips,
        }
        (run_directory / "run.json").write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        logger.info("Evaluation run completed | run_directory=%s", run_directory)
        if arguments.run_path_file is not None:
            arguments.run_path_file.write_text(str(run_directory.resolve()) + "\n", encoding="utf-8")
        print(run_directory)
        return 0
    except Exception:
        logger.exception("Evaluation run failed | run_directory=%s", run_directory)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
