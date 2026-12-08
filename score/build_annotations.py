"""Построить служебные CSV score/data из компактных JSON-аннотаций CVAT."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
SCENARIO_FIELDS = (
    "label", "capture_mode", "lighting", "distance", "occlusion", "distractors", "people",
)
MANIFEST_FIELDS = ("clip_id", "video_file", "source_id", "apartment_id", "room_id", "person_id", "camera_setup_id", "fps", "n_frames", "width", "height", *SCENARIO_FIELDS)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fall", "adl", "all"), default="all")
    parser.add_argument("--layout", choices=("internet",), default="internet", help="Плоские videos/annotations без идентификаторов квартиры")
    parser.add_argument("--source-id", default=None, help="ID из sources.csv; иначе сохранить прежнее значение")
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


def read_manifest(path: Path) -> tuple[tuple[str, ...], dict[str, dict[str, str]]]:
    if not path.is_file():
        return (), {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        rows = {row["clip_id"]: row for row in reader if row.get("clip_id")}
        return fields, rows


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    )
    temporary_path = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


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
        occlusion = attributes(track).get("occlusion", "none")
        for shape_index, box in enumerate(shapes):
            occlusion = attributes(box).get("occlusion", occlusion)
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
                person_frames[frame].append({"occlusion": occlusion, "track_id": track_id, "xtl": values[0], "ytl": values[1], "xbr": values[2], "ybr": values[3]})

    boundaries = {}
    action_names = set()
    allowed = {"fall", "sit_down", "lie_down", "rise", "sit_on_floor", "slide_down_wall", "crouch", "bend", "kneel", "walk", "other"}
    for tag in payload["tags"]:
        if tag.get("label") != "action_event":
            continue
        values = attributes(tag)
        action, phase = values.get("action"), values.get("phase")
        frame = int(tag["frame"])
        if action not in allowed or phase not in {"start", "end", "touch_floor"} or not 0 <= frame < n_frames:
            raise ValueError(f"{path}: invalid action_event at frame {frame}")
        if phase in boundaries:
            raise ValueError(f"{path}: duplicate phase {phase}; expected one target action")
        boundaries[phase] = (frame, values)
        action_names.add(action)
    if len(action_names) != 1 or "start" not in boundaries:
        raise ValueError(f"{path}: expected one target action with start")
    action = action_names.pop()
    if "end" not in boundaries:
        boundaries["end"] = (n_frames - 1, {})
    if action != "fall" and "touch_floor" in boundaries:
        raise ValueError(f"{path}: non-fall has touch_floor")
    start, values = boundaries["start"]
    record = {"action": action, "start_action_frame": start}
    for phase, field in (("touch_floor", "touch_floor_frame"), ("end", "end_action_frame")):
        if phase in boundaries:
            frame = boundaries[phase][0]
            if frame <= start:
                raise ValueError(f"{path}: {phase} must follow start")
            record[field] = frame
    if "end" in boundaries and "touch_floor" in boundaries and boundaries["touch_floor"][0] > boundaries["end"][0]:
        raise ValueError(f"{path}: touch_floor follows end")
    if action == "fall":
        for field, options in (("fall_direction", {"forward", "backward", "left", "right", "unknown"}), ("fall_origin", {"standing", "chair", "bed", "other", "unknown"})):
            if values.get(field) not in options:
                raise ValueError(f"{path}: invalid {field} on start")
            record[field] = values[field]
    actions = [record]
    presence: list[dict[str, object]] = []
    range_start, range_key = 0, None
    for frame in range(n_frames + 1):
        boxes = person_frames.get(frame, []) if frame < n_frames else []
        key = (
            bool(boxes), len(boxes),
            any(box["xtl"] <= 0 or box["ytl"] <= 0 or box["xbr"] >= width or box["ybr"] >= height for box in boxes),
            max((box["occlusion"] for box in boxes), key=lambda value: {"none": 0, "partial": 1, "heavy": 2}[value], default="none"),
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
                "occlusion": range_key[3],
            })
            range_start, range_key = frame, key
    return actions, presence


def attributes(item: dict) -> dict[str, str]:
    return {str(a["name"]): str(a["value"]).strip() for a in item.get("attributes", [])}


def clip_info(path: Path, actions: list[dict], n_frames: int, fps: float) -> dict:
    payload = load_annotation(path)
    tags = [tag for tag in payload["tags"] if tag.get("label") == "clip_info"]
    if len(tags) != 1:
        raise ValueError(f"{path}: expected one clip_info")
    info = attributes(tags[0])
    choices = {
        "label": {"true", "false", "unknown"},
        "capture_mode": {"rgb", "ir"},
        "lighting": {"daylight", "artificial", "mixed", "low_light", "backlit"},
        "distance": {"close", "medium", "far"},
        "people": {"zero", "one", "two", "three_plus"},
    }
    for field, options in choices.items():
        if info.get(field) not in options:
            raise ValueError(f"{path}: invalid clip_info.{field}")
    distractors = info.get("distractors", "").split("|")
    if not set(distractors) <= {"none", "furniture", "reflection", "screen_or_poster", "animal", "other_person", "person_like_object"} or len(set(distractors)) != len(distractors) or ("none" in distractors and len(distractors) > 1):
        raise ValueError(f"{path}: invalid distractors")
    expected = "true" if actions[0]["action"] == "fall" else "false"
    if info["label"] not in {expected, "unknown"}:
        raise ValueError(f"{path}: label disagrees with target action")
    worst = 0
    levels = {"none": 0, "partial": 1, "heavy": 2}
    for track in payload["tracks"]:
        if track.get("label") != "person":
            continue
        current = attributes(track).get("occlusion")
        last, run = None, 0
        shapes = sorted(track["shapes"], key=lambda x: int(x["frame"]))
        by_frame = {int(shape["frame"]): shape for shape in shapes}
        outside = True
        for frame in range(n_frames):
            if frame in by_frame:
                shape = by_frame[frame]
                current = attributes(shape).get("occlusion", current)
                outside = shape.get("outside", False)
            if current not in levels and not outside:
                raise ValueError(f"{path}: person track missing occlusion")
            level = levels.get(current, 0) if not outside else 0
            run = run + 1 if level == last else 1
            last = level
            if run >= fps:
                worst = max(worst, level)
    return {field: info[field] for field in SCENARIO_FIELDS if field != "occlusion"} | {"occlusion": list(levels)[worst]}


def prepare_dataset(
    name: str, source_id: str | None,
) -> tuple[tuple[str, ...], list[dict[str, object]], dict]:
    dataset = DATA_ROOT / name
    old_fields, existing = read_manifest(dataset / "manifest.csv")
    fields = MANIFEST_FIELDS + tuple(field for field in old_fields if field not in MANIFEST_FIELDS)
    manifest, events = [], {}
    videos = sorted((dataset / "videos").glob("*.mp4"))
    if not videos:
        raise ValueError(f"{dataset}: no MP4 files")
    for video in videos:
        clip_id = video.stem
        annotation = dataset / "annotations" / f"{clip_id}.json"
        if not annotation.is_file():
            raise ValueError(f"{video}: missing annotation")
        fps, n_frames, width, height = video_metadata(video)
        actions, presence = parse_json(annotation, clip_id, n_frames, width, height)
        info = clip_info(annotation, actions, n_frames, fps)
        previous = existing.get(clip_id, {})
        source = source_id if source_id is not None else (previous.get("source_id") or "")
        if source:
            sources = read_sources()
            if source not in sources:
                raise ValueError(f"{clip_id}: unknown source_id={source}")
        manifest.append({
            **previous,
            "clip_id": clip_id, "video_file": video.name, "source_id": source,
            "fps": f"{fps:.9g}", "n_frames": n_frames, "width": width, "height": height, **info,
        })
        events[clip_id] = {"actions": actions, "presence": presence}
    return fields, manifest, events


def read_sources() -> set[str]:
    with (DATA_ROOT / "sources.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["source_id"] for row in csv.DictReader(stream)}


def main() -> int:
    args = arguments()
    seen = set()
    for video in DATA_ROOT.glob("*/videos/*.mp4"):
        key = video.stem.casefold()
        if key in seen:
            raise ValueError(f"Duplicate clip_id: {video.stem}")
        seen.add(key)
    names = ("fall", "adl") if args.dataset == "all" else (args.dataset,)
    prepared = [(name, *prepare_dataset(name, args.source_id)) for name in names]
    for name, fields, manifest, events in prepared:
        if not args.check:
            dataset = DATA_ROOT / name
            write_csv(dataset / "manifest.csv", fields, manifest)
            (dataset / "actions.json").write_text(
                json.dumps({"schema_version": 2, "clips": events}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print(f"[{'OK' if args.check else 'WRITE'}] {name}: clips={len(manifest)}, actions={len(events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
