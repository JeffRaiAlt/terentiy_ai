"""Построить служебные CSV score/data из компактных JSON-аннотаций CVAT."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
SCENARIO_FIELDS = (
    "lighting", "pose", "distance", "occlusion", "distractors", "people", "room",
)
MANIFEST_FIELDS = ("clip_id", "video_file", "fps", "n_frames", *SCENARIO_FIELDS)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fall", "adl", "all"), default="all")
    parser.add_argument("--check", action="store_true", help="Проверить входные JSON/MP4, не записывая CSV")
    return parser.parse_args()


def video_metadata(path: Path) -> tuple[float, int, int, int]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate,nb_frames,width,height", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = (int(value) for value in stream["avg_frame_rate"].split("/"))
    if not denominator or not stream.get("nb_frames"):
        raise ValueError(f"Cannot determine FPS/frame count: {path}")
    fps = numerator / denominator
    # После перекодирования FFmpeg иногда записывает 24 FPS как 24.000384.
    # Для manifest сохраняем читаемую номинальную частоту, если отличие меньше 0.001.
    nominal_fps = round(fps)
    if abs(fps - nominal_fps) < 0.001:
        fps = float(nominal_fps)
    return fps, int(stream["nb_frames"]), int(stream["width"]), int(stream["height"])


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        return {row["clip_id"]: row for row in csv.DictReader(stream) if row.get("clip_id")}


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_annotation(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    # Backup CVAT wraps one job into a list; API returns this job directly.
    if isinstance(payload, list):
        if len(payload) != 1 or not isinstance(payload[0], dict):
            raise ValueError(f"{path}: expected annotations for exactly one job")
        payload = payload[0]
    if not isinstance(payload, dict) or not isinstance(payload.get("tracks"), list) or not isinstance(payload.get("tags"), list):
        raise ValueError(f"{path}: not a CVAT annotations JSON")
    return payload


def parse_json(path: Path, clip_id: str, n_frames: int, width: int, height: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    payload = load_annotation(path)
    person_frames: dict[int, list[dict[str, object]]] = defaultdict(list)
    track_ids: set[str] = set()
    for index, track in enumerate(payload["tracks"], start=1):
        if not isinstance(track, dict) or track.get("label") != "person":
            continue
        # API supplies id; task backup omits it, where one-based track order is
        # the identifier displayed by CVAT and used in subject_track_id.
        track_id = str(track.get("id", index))
        track_ids.add(track_id)
        shapes = sorted(
            (shape for shape in track.get("shapes", []) if isinstance(shape, dict) and shape.get("type") == "rectangle"),
            key=lambda shape: int(shape["frame"]),
        )
        for shape_index, box in enumerate(shapes):
            start = int(box["frame"])
            stop = int(shapes[shape_index + 1]["frame"]) if shape_index + 1 < len(shapes) else n_frames
            if start < 0 or start >= n_frames or stop <= start or stop > n_frames:
                raise ValueError(f"{path}: invalid person track frame range")
            if box.get("outside", False):
                continue
            points = box.get("points", [])
            if not isinstance(points, list) or len(points) != 4:
                raise ValueError(f"{path}: person track {track_id} has invalid rectangle")
            next_points = shapes[shape_index + 1].get("points", points) if shape_index + 1 < len(shapes) else points
            if not isinstance(next_points, list) or len(next_points) != 4:
                raise ValueError(f"{path}: person track {track_id} has invalid next rectangle")
            for frame in range(start, stop):
                ratio = (frame - start) / (stop - start) if stop > start else 0
                values = [float(left) + (float(right) - float(left)) * ratio for left, right in zip(points, next_points)]
                person_frames[frame].append({"track_id": track_id, "xtl": values[0], "ytl": values[1], "xbr": values[2], "ybr": values[3]})

    actions: list[dict[str, object]] = []
    tags: dict[tuple[str, str], list[tuple[int, str, str]]] = defaultdict(list)
    for tag in payload["tags"]:
        if not isinstance(tag, dict) or tag.get("label") != "action_event":
            continue
        values = {str(item.get("name")): str(item.get("value", "")).strip() for item in tag.get("attributes", []) if isinstance(item, dict)}
        subject, action, phase = values.get("subject_track_id", ""), values.get("action", ""), values.get("phase", "")
        rise_from = values.get("rise_from", "")
        if subject not in track_ids:
            raise ValueError(f"{path}: action_event refers to absent person track {subject!r}")
        if action not in {"fall", "sit_down", "lie_down", "rise"}:
            raise ValueError(f"{path}: invalid action {action!r}")
        if phase not in {"start", "end", "touch_floor"}:
            raise ValueError(f"{path}: invalid phase {phase!r}")
        frame = int(tag["frame"])
        if not 0 <= frame < n_frames:
            raise ValueError(f"{path}: action_event outside video at frame {frame}")
        tags[(subject, action)].append((frame, phase, rise_from))

    for (subject, action), boundaries in sorted(tags.items()):
        boundaries.sort()
        expected_end = "touch_floor" if action == "fall" else "end"
        if len(boundaries) % 2:
            raise ValueError(f"{path}: action {action} for track {subject} has no paired boundary")
        for index in range(0, len(boundaries), 2):
            start, end = boundaries[index:index + 2]
            if start[1] != "start" or end[1] != expected_end or start[0] >= end[0]:
                raise ValueError(f"{path}: expected start->{expected_end} for {action}, track {subject}")
            if action == "rise" and (start[2] not in {"floor", "chair", "bed", "other"} or start[2] != end[2]):
                raise ValueError(f"{path}: rise must have identical rise_from on both boundaries")
            if action != "rise" and (start[2] != "n/a" or end[2] != "n/a"):
                raise ValueError(f"{path}: {action} must use rise_from=n/a")
            record: dict[str, object] = {
                "subject_track_id": subject,
                "action": action,
                "start_action_frame": start[0],
            }
            if action == "fall":
                record["touch_floor_frame"] = end[0]
            else:
                record["end_action_frame"] = end[0]
            if action == "rise":
                record["rise_from"] = start[2]
            actions.append(record)

    actions.sort(key=lambda item: int(item["start_action_frame"]))
    presence: list[dict[str, object]] = []
    range_start, range_key = 0, None
    for frame in range(n_frames + 1):
        boxes = person_frames.get(frame, []) if frame < n_frames else []
        key = (
            bool(boxes), len(boxes),
            any(box["xtl"] <= 0 or box["ytl"] <= 0 or box["xbr"] >= width or box["ybr"] >= height for box in boxes),
        )
        if range_key is None:
            range_key = key
        elif key != range_key:
            presence.append({
                "start_frame": range_start,
                "end_frame": frame - 1,
                "present": range_key[0],
                "person_count": range_key[1],
                "truncated": range_key[2],
            })
            range_start, range_key = frame, key
    return actions, presence


def build_dataset(name: str, check: bool) -> None:
    dataset = DATA_ROOT / name
    videos, annotations = dataset / "videos", dataset / "annotations"
    existing = read_manifest(dataset / "manifest.csv")
    manifest, events = [], {}
    skipped: list[str] = []
    video_paths = sorted(videos.glob("*.mp4"))
    if not video_paths:
        raise ValueError(f"{dataset}: no MP4 files")
    for video in video_paths:
        clip_id = video.stem
        annotation = annotations / f"{clip_id}.json"
        if not annotation.is_file():
            skipped.append(clip_id)
            print(f"[SKIP] {name}: {clip_id} has no annotations JSON")
            continue
        fps, n_frames, width, height = video_metadata(video)
        clip_actions, clip_presence = parse_json(annotation, clip_id, n_frames, width, height)
        previous = existing.get(clip_id, {})
        scenario = {
            field: previous.get(field, "")
            for field in SCENARIO_FIELDS
        }
        manifest.append({"clip_id": clip_id, "video_file": video.name, "fps": f"{fps:.9g}", "n_frames": n_frames, **scenario})
        events[clip_id] = {"actions": clip_actions, "presence": clip_presence}
    if not manifest:
        raise ValueError(f"{dataset}: no clips with CVAT annotations JSON")
    if check:
        print(f"[OK] {name}: clips={len(manifest)}, actions={sum(len(item['actions']) for item in events.values())}")
        return
    write_csv(dataset / "manifest.csv", MANIFEST_FIELDS, manifest)
    (dataset / "actions.json").write_text(
        json.dumps({"schema_version": 1, "clips": events}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[WRITE] {name}: clips={len(manifest)}, actions={sum(len(item['actions']) for item in events.values())}, skipped={len(skipped)}")


def main() -> int:
    args = arguments()
    for dataset in (("fall", "adl") if args.dataset == "all" else (args.dataset,)):
        build_dataset(dataset, args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
