"""Create one fixed-width training row per source video."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import Counter, defaultdict
from functools import cache
from math import ceil
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = Path(__file__).resolve().parents[1]
PROJECT = SOURCE.parent
sys.path.insert(0, str(SOURCE))

from dataset.features import FRAME_VALUES, POSE_STATES, numeric, observation_features


CLIP_CATEGORIES = ("lighting", "occlusion", "distance", "capture_mode", "distractors", "people")
RULE_MEASUREMENTS = ("hip_downward_speed", "angular_velocity", "body_orientation_change", "terminal_body_angle",
                     "hip_below_baseline", "head_at_hip", "lower_body_at_upper_body_level")
GROUPS = {
    "geometry": ("torso_angle_first", "torso_angle_last", "hip_y_first", "hip_y_last", "bbox_aspect_median",
                 "head_y_median", "shoulder_y_median", "knee_angle_median"),
    "dynamics": ("hip_drop", "hip_down_speed_peak", "torso_turn_speed_peak", "hip_downward_seconds",
                 "hip_vertical_still_seconds"),
    "sequence": (*[f"{state}_ratio" for state in POSE_STATES], "horizontal_seconds", "horizontal_entries"),
    "observation_quality": ("interval_available", "frame_count", "track_frame_ratio", "pose_frame_ratio",
                            "person_confidence_mean", "pose_confidence_mean", "keypoint_confidence_mean",
                            "keypoint_confidence_min", "keypoint_missing_ratio_mean", "max_pose_gap_seconds",
                            "pose_attempt_count", "pose_recovery_count", "track_missed_count", "track_lost_count"),
    "rules": tuple(f"{name}_value_peak" for name in RULE_MEASUREMENTS),
    "image": FRAME_VALUES,
    "bbox_fast": ("bbox_fast_corner_density_mean",),
}
CONTEXT_FIELDS = ("clip_key", "target", "apartment_id", "split_group", "selected_track_id")
TABLE_COLUMNS = {
    "frames": ("frame_index", *FRAME_VALUES),
    "rule_results": ("frame_index", "track_id", "counterfactual", "rule", "value", "skip_reason"),
    "track_events": ("frame_index", "track_id", "event"),
    "pose_attempts": ("frame_index", "observation_index"),
}


def _samples(rows: list[tuple[float, dict]], field: str) -> list[tuple[float, float]]:
    return [(time, row[field]) for time, row in rows if numeric(row.get(field))]


def _values(rows: list[dict], field: str) -> list[float]:
    return [row[field] for row in rows if numeric(row.get(field))]


def _speeds(samples: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(t1 - t0, (v1 - v0) / (t1 - t0))
            for (t0, v0), (t1, v1) in zip(samples, samples[1:]) if 0 < t1 - t0 <= 0.25]


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def describe_interval(records: dict, start: float, end: float, video_end: float) -> dict:
    observations = records["observations"]
    frame_count = len(records["frames"])
    poses = sorted({time for time, row in observations if row.get("observation__pose_present")})
    torso = _samples(observations, "torso_angle_deg")
    hips = _samples(observations, "hip_y_norm")
    geometry = {}
    for name, samples in (("torso_angle", torso), ("hip_y", hips)):
        geometry[f"{name}_first"] = samples[0][1] if samples else None
        geometry[f"{name}_last"] = samples[-1][1] if samples else None
    for field in ("bbox_aspect", "head_y_norm", "shoulder_y_norm", "knee_angle_deg"):
        samples = _samples(observations, field)
        name = field.removesuffix("_norm").removesuffix("_deg")
        geometry[f"{name}_median"] = median(value for _, value in samples) if samples else None

    hip_speeds, turn_speeds = _speeds(hips), _speeds(torso)
    dynamics = {
        "hip_drop": hips[-1][1] - hips[0][1] if len(hips) > 1 else None,
        "hip_down_speed_peak": max((max(0.0, v) for _, v in hip_speeds), default=None),
        "torso_turn_speed_peak": max((abs(v) for _, v in turn_speeds), default=None),
        "hip_downward_seconds": sum(dt for dt, v in hip_speeds if v > 0.02) if hip_speeds else None,
        "hip_vertical_still_seconds": sum(dt for dt, v in hip_speeds if abs(v) <= 0.02) if hip_speeds else None,
    }
    sequence = {f"{state}_ratio": _mean([value for _, value in _samples(observations, f"pose_state__{state}")])
                for state in POSE_STATES}
    horizontal = _samples(observations, "pose_state__horizontal")
    continuous = [(t1 - t0, v0, v1) for (t0, v0), (t1, v1) in zip(horizontal, horizontal[1:])
                  if 0 < t1 - t0 <= 0.25]
    sequence["horizontal_seconds"] = sum(dt for dt, before, after in continuous if before and after) if continuous else None
    sequence["horizontal_entries"] = sum(before == 0 and after == 1 for _, before, after in continuous) if continuous else None

    quality = {"interval_available": int(bool(frame_count)), "frame_count": frame_count}
    if frame_count:
        boundaries = [start, *poses, min(end, video_end)]
        quality.update({
            "track_frame_ratio": len({time for time, _ in observations}) / frame_count,
            "pose_frame_ratio": len(poses) / frame_count,
            "max_pose_gap_seconds": max(b - a for a, b in zip(boundaries, boundaries[1:])),
            "pose_attempt_count": len(records["pose_attempts"]),
            **{name: sum(row["event"] == event for row in records["track_events"]) for name, event in (
                ("pose_recovery_count", "pose_recovery"), ("track_missed_count", "missed"), ("track_lost_count", "lost"),
            )},
        })
    for field in ("person_confidence", "pose_confidence", "keypoint_missing_ratio"):
        quality[f"{field}_mean"] = _mean([value for _, value in _samples(observations, f"observation__{field}")])
    quality["keypoint_confidence_mean"] = _mean(
        [value for _, value in _samples(observations, "observation__keypoint_confidence_mean")]
    )
    quality["keypoint_confidence_min"] = min(
        (value for _, value in _samples(observations, "observation__keypoint_confidence_min")), default=None
    )
    rules = {}
    for rule in RULE_MEASUREMENTS:
        observed = [row["value"] for row in records["rule_results"] if row["rule"] == rule
                    and numeric(row["value"]) and row["skip_reason"] is None and not row["counterfactual"]]
        rules[f"{rule}_value_peak"] = max(observed, key=abs, default=None)
    return {
        "geometry": geometry, "dynamics": dynamics, "sequence": sequence, "observation_quality": quality,
        "rules": rules, "image": {field: _mean(_values(records["frames"], field)) for field in FRAME_VALUES},
        "bbox_fast": {"bbox_fast_corner_density_mean": _mean(
            [value for _, value in _samples(observations, "observation__bbox_fast_corner_density")]
        )},
    }


@cache
def _annotations(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))["clips"]


def clip_target(clip: dict, annotations: Path) -> int | None:
    path = annotations / clip["dataset"] / "actions.json"
    entry = _annotations(path).get(clip["clip_id"]) if path.is_file() else None
    if entry is None or "actions" not in entry:
        return None
    if any(action["action"] == "fall" for action in entry["actions"]):
        return 1
    return 0 if clip["dataset"] == "adl" else None


def primary_track(observations: list[dict]) -> int | None:
    detected, posed, first = defaultdict(set), defaultdict(set), {}
    for row in observations:
        track, frame = row["track_id"], row["frame_index"]
        if track is None:
            continue
        detected[track].add(frame)
        if row["pose_present"]:
            posed[track].add(frame)
        first[track] = min(first.get(track, frame), frame)
    return min(detected, key=lambda track: (-len(posed[track]), -len(detected[track]), first[track], track), default=None)


def extract_clip(tables: Path, clip: dict, observations: list[dict], times: dict, point_names: tuple[str, ...],
                 slots: int, step: float, duration: float) -> tuple[int | None, dict]:
    track = primary_track(observations)
    intervals = defaultdict(lambda: defaultdict(list))
    indices = set()
    for row in observations:
        if track is not None and row["track_id"] == track:
            time = row["timestamp_seconds"]
            intervals[int(time / step)]["observations"].append(
                (time, observation_features(row, clip["width"], clip["height"], point_names))
            )
            indices.add((row["frame_index"], row["observation_index"]))
    for name, columns in TABLE_COLUMNS.items():
        rows = pq.read_table(tables / f"{name}.parquet", columns=list(columns),
                             filters=[("clip_key", "=", clip["clip_key"])]).to_pylist()
        if name == "frames" and sorted(row["frame_index"] for row in rows) != sorted(times):
            raise ValueError(f"{clip['clip_key']}: frames.parquet is out of sync")
        for row in rows:
            frame = row["frame_index"]
            belongs = (name == "frames" or (name == "pose_attempts" and (frame, row["observation_index"]) in indices)
                       or (name in ("track_events", "rule_results") and track is not None and row["track_id"] == track))
            if belongs:
                intervals[int(times[frame] / step)][name].append(row)
    result = {}
    for slot in range(slots):
        record = intervals[slot]
        record["observations"].sort(key=lambda row: row[0])
        groups = describe_interval(record, slot * step, (slot + 1) * step, duration)
        result.update({f"feature__{group}__{field}_s{slot:02}": value
                       for group, fields in groups.items() for field, value in fields.items()})
    return track, result


def build(tables: Path, annotations: Path, output: Path, step: float) -> None:
    clips = pq.read_table(tables / "clips.parquet").to_pylist()
    by_clip = defaultdict(list)
    observation_table = pq.read_table(tables / "observations.parquet")
    fields = set(observation_table.column_names)
    point_names = tuple(sorted(name[:-11] for name in fields if name.endswith("_confidence")
                               and f"{name[:-11]}_x" in fields and f"{name[:-11]}_y" in fields))
    if not point_names or "bbox_fast_corner_density" not in fields:
        raise ValueError("Use synchronized observations with keypoints and bbox FAST density")
    for row in observation_table.to_pylist():
        by_clip[row["clip_key"]].append(row)
    keys = {clip["clip_key"] for clip in clips}
    if not keys or keys != set(by_clip) or len(keys) != len(clips):
        raise ValueError("clips.parquet and observations.parquet cover different clip keys")
    durations = {}
    times_by_clip = {}
    for clip in clips:
        key = clip["clip_key"]
        observations = by_clip[key]
        times = {row["frame_index"]: row["timestamp_seconds"] for row in observations}
        if sorted(times) != list(range(clip["n_frames"])):
            raise ValueError(f"{key}: observed frames differ from clips.parquet")
        times_by_clip[key] = times
        durations[key] = times[clip["n_frames"] - 1] + 1 / clip["fps"]
    slots = ceil(max(durations.values()) / step - 1e-9)
    categories = {name: sorted({clip[name] for clip in clips if clip.get(name)}) for name in CLIP_CATEGORIES}
    clip_columns = {
        name: [(f"feature__clip__{name}__missing", None),
               *[(f"feature__clip__{name}__value_{quote(option, safe='')}", option) for option in options]]
        for name, options in categories.items()
    }
    column_groups = {group: [f"feature__{group}__{field}_s{slot:02}"
                             for slot in range(slots) for field in fields] for group, fields in GROUPS.items()}
    column_groups["clip"] = [column for options in clip_columns.values() for column, _ in options]
    rows = []
    for clip in clips:
        key, apartment = clip["clip_key"], clip.get("apartment_id")
        track, features = extract_clip(tables, clip, by_clip[key], times_by_clip[key], point_names, slots, step, durations[key])
        features.update({column: float((clip.get(name) or None) == option)
                         for name, options in clip_columns.items() for column, option in options})
        rows.append({
            "clip_key": key, "target": clip_target(clip, annotations), "apartment_id": apartment,
            "split_group": f"apartment/{apartment}" if apartment else f"clip/{key}", "selected_track_id": track, **features,
        })
    feature_columns = [column for columns in column_groups.values() for column in columns]
    schema = pa.schema([
        pa.field("clip_key", pa.string()), pa.field("target", pa.int8()), pa.field("apartment_id", pa.string()),
        pa.field("split_group", pa.string()), pa.field("selected_track_id", pa.int64()),
        *(pa.field(name, pa.float64()) for name in feature_columns),
    ], metadata={"interval_seconds": str(step), "interval_count": str(slots)})
    manifest = output.with_suffix(".features.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".clips-") as temporary:
        staged = Path(temporary)
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), staged / output.name)
        (staged / manifest.name).write_text(json.dumps({
            "interval_seconds": step, "interval_count": slots,
            "groups": {name: {"columns": columns} for name, columns in column_groups.items()},
            "non_features": CONTEXT_FIELDS, "target": "target",
            "counts": {str(key): value for key, value in Counter(row["target"] for row in rows).items()},
        }, indent=2) + "\n", encoding="utf-8")
        (staged / output.name).replace(output)
        (staged / manifest.name).replace(manifest)
    print(f"{output} | {len(rows)} clips | {slots} intervals | {len(feature_columns)} features")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config/V1/extractor.toml")
    parser.add_argument("--tables-dir", type=Path)
    parser.add_argument("--annotations-root", type=Path, default=PROJECT.parent / "score/data")
    parser.add_argument("--output", type=Path, default=PROJECT / "var/dataset/clip_dataset.parquet")
    args = parser.parse_args()
    config = args.config.resolve()
    with config.open("rb") as stream:
        settings = tomllib.load(stream)
    step = settings.get("clip_dataset", {}).get("interval_seconds", 1.0)
    if not numeric(step) or step <= 0:
        parser.error("clip_dataset.interval_seconds must be finite and positive")
    tables = args.tables_dir or (config.parent / settings["output"]["directory"]).resolve()
    build(tables, args.annotations_root, args.output, step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
