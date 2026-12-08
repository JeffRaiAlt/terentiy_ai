"""Build a flat causal window dataset from a score trace and CVAT annotations."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tomllib
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = Path(__file__).resolve().parents[1]
PROJECT = SOURCE.parent
sys.path.insert(0, str(SOURCE))

from dataset.features import FRAME_VALUES, STATE_VALUES, Timeline, feature_group, numeric, observation_features, summarize, values
from dataset.labels import AnnotationCatalog
from dataset.settings import WindowSettings, complete_slots, history_intervals

INPUTS = ("observations", "frames", "track_states", "track_events", "rule_results",
          "rule_measurements", "pose_attempts", "pose_attempt_reasons")
RULE_KEY = ("frame_index", "track_id", "track_report_index", "counterfactual", "rule_index")
FRAME_EVENT_VALUES = ("cost", "elapsed_seconds", "center_distance", "keypoint_distance", "scale_ratio",
                      "pose_missing", "missed_frames")
CLIP_CATEGORIES = ("lighting", "occlusion", "distance", "capture_mode", "distractors", "people")
CLIP_METADATA = ("dataset", "clip_id", "video_file", "source_id", "room_id", "camera_setup_id", *CLIP_CATEGORIES)
GROUPS = {
    "geometry": "Normalized bbox and named keypoint coordinates, torso and knee angles, hip, head and shoulders.",
    "dynamics": "Changes, signed speeds, and accelerations from past timestamps within the interval.",
    "sequence": "Standing-like, seated-like, horizontal and unknown pose states, durations and transitions.",
    "observation_quality": "Detector, pose and keypoint confidence, pose coverage, gaps, tracker and pose-attempt signals.",
    "rules": "Actual rule measurements, thresholds, margins, scores, evaluation counts and decision state.",
    "image": "Full-frame sharpness, brightness, contrast and dark/bright pixel fractions.",
    "bbox_fast": "FAST corner density inside the saved person bounding box.",
    "clip": "One-hot lighting, occlusion, distance, capture mode, distractors and people.",
}
INDEX_FIELDS = [
    ("clip_key", pa.string()), ("track_id", pa.int64()), ("slot_index", pa.int64()),
    ("window_start_seconds", pa.float64()), ("window_end_seconds", pa.float64()),
    ("is_padding", pa.bool_()), ("track_active", pa.bool_()), ("eligible_for_training", pa.bool_()),
    ("label", pa.string()), ("label_status", pa.string()), ("target", pa.int8()),
    ("apartment_id", pa.string()), ("split_group", pa.string()),
    *((name, pa.string()) for name in CLIP_METADATA),
]


def read_clip(tables: Path, name: str, clip_key: str) -> list[dict]:
    path = tables / f"{name}.parquet"
    return pq.read_table(path, filters=[("clip_key", "=", clip_key)]).to_pylist()


class ClipSignals:
    def __init__(self, clip: dict, rows: dict[str, list[dict]], point_names: tuple[str, ...]) -> None:
        self.observations = rows["observations"]
        self.times: dict[int, float] = {}
        self.tracks: dict[int | None, list[tuple[float, dict[str, float]]]] = defaultdict(list)
        self.track_times: dict[int | None, set[float]] = defaultdict(set)
        frame_counts = {}
        observation_tracks = {}
        for row in self.observations:
            index, time, track = row["frame_index"], row["timestamp_seconds"], row["track_id"]
            if not numeric(time) or self.times.setdefault(index, time) != time:
                raise ValueError(f"{clip['clip_key']}: inconsistent frame timestamp at {index}")
            frame_counts[index] = values(row, ("frame_detection_count", "frame_pose_count"), "frame__")
            observation_tracks[index, row["observation_index"]] = track
            if track is not None:
                self.tracks[track].append((time, observation_features(row, clip["width"], clip["height"], point_names)))
                self.track_times[track].add(time)
        indices = list(range(clip["n_frames"]))
        if sorted(self.times) != indices or any(self.times[i] >= self.times[i + 1] for i in indices[:-1]):
            raise ValueError(f"{clip['clip_key']}: expected one increasing timestamp per source frame")
        if not indices or self.times[0] != 0 or not numeric(clip["fps"]) or clip["fps"] <= 0:
            raise ValueError(f"{clip['clip_key']}: expected a nonempty video timeline starting at zero")
        self.duration = self.times[indices[-1]] + 1 / clip["fps"]
        if sorted(row["frame_index"] for row in rows["frames"]) != indices:
            raise ValueError(f"{clip['clip_key']}: frames.parquet must contain each source frame exactly once")
        for row in rows["frames"]:
            frame_counts[row["frame_index"]].update(values(row, FRAME_VALUES, "frame__"))
        self.frame_timeline = Timeline([(self.times[index], fields) for index, fields in frame_counts.items()])
        self._add_trace(rows, observation_tracks)

    def _add(self, row: dict, fields: dict[str, float], track: int | None = None) -> None:
        track = row.get("track_id") if track is None else track
        if track is None:
            return
        time = self.times[row["frame_index"]]
        if row.get("timestamp_seconds", time) != time:
            raise ValueError(f"Trace timestamp disagrees with observation at frame {row['frame_index']}")
        self.tracks[track].append((time, fields))

    def _add_trace(self, rows: dict[str, list[dict]], observation_tracks: dict) -> None:
        for row in rows["track_states"]:
            features = values(row, STATE_VALUES, "state__")
            for status in ("not_candidate", "candidate", "cooldown", "fall_confirmed"):
                features[f"state__status_{status}"] = float(row["status"] == status)
            features["state__confirmation_reset"] = float(row["confirmation_reset_reason"] is not None)
            features["state__confirmation_wait"] = float(row["confirmation_wait_reason"] is not None)
            self._add(row, features)
        for row in rows["track_events"]:
            features = values(row, FRAME_EVENT_VALUES, "tracking__")
            for event in ("new_track", "iou", "pose_recovery", "missed", "lost"):
                features[f"tracking__event_{event}"] = float(row["event"] == event)
            self._add(row, features)
        prefixes = {}
        for row in rows["rule_results"]:
            if row["counterfactual"]:
                continue
            prefix = f"rule__{row['stage']}__{row['rule']}__"
            prefixes[tuple(row[name] for name in RULE_KEY)] = prefix
            features = values(row, ("value", "threshold", "margin", "score", "weight"), prefix)
            skipped = row["skip_reason"] is not None
            features[prefix + "evaluated"] = float(not skipped)
            if not skipped:
                features[prefix + "passed"] = float(row["passed"])
            self._add(row, features)
        for row in rows["rule_measurements"]:
            prefix = prefixes.get(tuple(row[name] for name in RULE_KEY))
            if prefix is None or row.get("value_index") is not None:
                continue
            for field in ("numeric_value", "integer_value", "boolean_value"):
                if numeric(row.get(field)):
                    self._add(row, {f"{prefix}parameter__{row['name']}": float(row[field])})
        for row in rows["pose_attempts"]:
            track = observation_tracks[row["frame_index"], row["observation_index"]]
            if track is not None:
                self._add(row, values(row, ("raw_candidates", "usable_candidates", "selected"), "attempt__"), track)
        for row in rows["pose_attempt_reasons"]:
            track = observation_tracks[row["frame_index"], row["observation_index"]]
            if track is not None:
                self._add(row, {f"attempt__reason__{row['reason']}": 1.0}, track)


class WindowDataset:
    def __init__(self, step: float, lag_count: int | None, positive_seconds: float, annotations: AnnotationCatalog) -> None:
        self.step, self.lag_count, self.positive_seconds = step, lag_count, positive_seconds
        self.annotations = annotations

    def slot_count(self, duration: float) -> int:
        return complete_slots(duration, self.step)

    def clip_rows(self, clip: dict, signals: ClipSignals, slots: int, context_features: dict[str, float] | None = None):
        target = self.annotations.load(clip, signals.times, signals.observations)
        count = self.slot_count(signals.duration)
        lag_count = self.lag_count or slots
        for track in sorted(signals.tracks) if signals.tracks else [None]:
            timeline = Timeline(signals.tracks.get(track, []))
            detection_times = sorted(signals.track_times.get(track, ()))
            for slot in range(1, slots + 1):
                end = round(slot * self.step, 12)
                start = round(end - self.step * lag_count, 12)
                padding = slot > count
                last_bin_start = round(end - self.step, 12)
                track_active = any(last_bin_start <= t < end for t in detection_times)
                if not track_active:
                    track_active = any(
                        any(name.startswith("tracking__") and value and name.endswith(("missed", "lost"))
                            for name, value in fields.items())
                        for _, fields in timeline.between(last_bin_start, end)
                    )
                label = target.at(track, end, self.positive_seconds) if not padding and track_active else "ignore"
                eligible = label in {"fall", "non_fall"}
                row = {
                    "clip_key": clip["clip_key"], "track_id": track, "slot_index": slot,
                    "window_start_seconds": max(0.0, start), "window_end_seconds": end, "is_padding": padding,
                    "track_active": track_active and not padding, "eligible_for_training": eligible,
                    "label": label, "label_status": target.status,
                    "target": int(label == "fall") if eligible else None,
                    "apartment_id": clip.get("apartment_id"), "split_group": (
                        f"apartment/{clip['apartment_id']}" if clip.get("apartment_id") else f"clip/{clip['clip_key']}"
                    ),
                    **{name: clip.get(name) for name in CLIP_METADATA},
                }
                if not padding:
                    row.update(context_features or {})
                    row.update(self._segment(timeline, signals.frame_timeline, start, end, "window", full=True))
                    for lag in range(lag_count):
                        low = round(end - (lag + 1) * self.step, 12)
                        high = round(end - lag * self.step, 12)
                        row.update(self._segment(timeline, signals.frame_timeline, low, high, f"lag{lag}", full=False))
                yield row

    @staticmethod
    def _segment(track: Timeline, frames: Timeline, start: float, end: float, suffix: str, *, full: bool) -> dict:
        frame_series = frames.between(start, end)
        track_series = track.between(start, end)
        series = summarize(sorted(track_series + frame_series, key=lambda row: row[0]), full=full)
        poses = [time for time, fields in track_series if fields.get("observation__pose_present")]
        series["observed_seconds"] = max(0.0, end - max(0.0, start))
        series["frame_count"] = len(frame_series)
        series["interval_available"] = int(bool(frame_series))
        series["pose_frame_ratio"] = len(set(poses)) / len(frame_series) if frame_series else None
        if frame_series:
            boundaries = [max(0.0, start), *sorted(set(poses)), end]
            series["max_pose_gap_seconds"] = max(right - left for left, right in zip(boundaries, boundaries[1:]))
        return {f"feature__{feature_group(name)}__{name}__{suffix}": value for name, value in series.items()}


def clip_features(clip: dict, categories: dict[str, list[str]]) -> dict[str, float]:
    result = {}
    for name, possible in categories.items():
        value = clip.get(name)
        prefix = f"feature__clip__{name}__"
        result[prefix + "missing"] = float(not value)
        for option in possible:
            result[prefix + f"value_{quote(option, safe='')}"] = float(value == option)
    return result


def _read_durations(path: Path, clips: list[dict]) -> dict[str, float]:
    ends: dict[str, float] = {}
    for fields in pq.read_table(path, columns=["clip_key", "timestamp_seconds"]).to_pylist():
        key, timestamp = fields["clip_key"], fields["timestamp_seconds"]
        if not numeric(timestamp):
            raise ValueError(f"{key}: invalid observation timestamp")
        ends[key] = max(ends.get(key, 0.0), timestamp)
    keys = [clip["clip_key"] for clip in clips]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(ends):
        raise ValueError("clips.parquet and observations.parquet must cover the same unique clip keys")
    return {clip["clip_key"]: ends[clip["clip_key"]] + 1 / clip["fps"] for clip in clips}


def build(tables: Path, output: Path, dataset: WindowDataset, requested_slots: int | None) -> None:
    observations_path = tables / "observations.parquet"
    with pq.ParquetFile(observations_path) as source:
        fields = set(source.schema_arrow.names)
        if "bbox_fast_corner_density" not in fields:
            raise ValueError("Run sync_tables.bat to add bbox_fast_corner_density before building the dataset")
        points = tuple(sorted(name[:-11] for name in fields if name.endswith("_confidence")
                              and f"{name[:-11]}_x" in fields and f"{name[:-11]}_y" in fields))
    if not points:
        raise ValueError("No keypoint triplets in observations.parquet")
    clips = pq.read_table(tables / "clips.parquet").to_pylist()
    durations = _read_durations(observations_path, clips)
    required_slots = max(map(dataset.slot_count, durations.values()))
    slots = required_slots if requested_slots is None else requested_slots
    if slots < required_slots or slots <= 0:
        raise ValueError(f"Need at least {max(1, required_slots)} slots for current source clips")
    categories = {name: sorted({clip[name] for clip in clips if clip.get(name)}) for name in CLIP_CATEGORIES}
    metadata = {
        "schema_version": "2", "slots_per_track": str(slots), "step_seconds": str(dataset.step),
        "history_intervals": str(dataset.lag_count or slots), "positive_seconds": str(dataset.positive_seconds),
        "feature_prefix": "feature__", "training_filter": "eligible_for_training = true",
    }
    feature_names: set[str] = set()
    counts: Counter = Counter()
    label_status_by_clip: Counter = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".windows-") as staging:
        directory = Path(staging)
        spool = directory / "rows.bin"
        with spool.open("wb") as stream:
            for index, clip in enumerate(clips, 1):
                key = clip["clip_key"]
                print(f"[{index}/{len(clips)}] {key}", file=sys.stderr, flush=True)
                signals = ClipSignals(clip, {name: read_clip(tables, name, key) for name in INPUTS}, points)
                rows = list(dataset.clip_rows(clip, signals, slots, clip_features(clip, categories)))
                label_status_by_clip[rows[0]["label_status"]] += 1
                for row in rows:
                    feature_names.update(field for field in row if field.startswith("feature__"))
                    counts[row["label"]] += 1
                    counts["padding"] += row["is_padding"]
                pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
        grouped = {group: {"description": description, "columns": sorted(
            field for field in feature_names if field.startswith(f"feature__{group}__")
        )} for group, description in GROUPS.items()}
        if any(not definition["columns"] for definition in grouped.values()):
            missing = [name for name, definition in grouped.items() if not definition["columns"]]
            raise ValueError(f"Missing feature groups: {', '.join(missing)}")
        features = [column for group in grouped.values() for column in group["columns"]]
        schema = pa.schema([*(pa.field(n, t) for n, t in INDEX_FIELDS),
                            *(pa.field(n, pa.float64()) for n in features)], metadata=metadata)
        staged = directory / output.name
        with spool.open("rb") as stream, pq.ParquetWriter(staged, schema) as writer:
            for _ in clips:
                rows = pickle.load(stream)
                writer.write_table(pa.Table.from_pylist(rows, schema=schema), row_group_size=2048)
        feature_manifest = output.with_suffix(".features.json")
        staged_manifest = directory / feature_manifest.name
        staged_manifest.write_text(json.dumps({
            "settings": metadata, "counts": dict(counts), "label_status_by_clip": dict(label_status_by_clip),
            "groups": grouped, "target": "target",
            "non_features": [name for name, _ in INDEX_FIELDS],
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(output)
        staged_manifest.replace(feature_manifest)
    print(f"{output} | {slots} slots per track | {counts['fall'] + counts['non_fall'] + counts['ignore']} rows | "
          f"{len(features)} features")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config" / "V1" / "extractor.toml")
    parser.add_argument("--tables-dir", type=Path)
    parser.add_argument("--annotations-root", type=Path, default=PROJECT.parent / "score" / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--step", type=float, help="Decision step in seconds")
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--history-seconds", type=float, help="History in seconds")
    history.add_argument("--history-intervals", type=int, help="Number of past intervals")
    parser.add_argument("--positive-seconds", type=float)
    parser.add_argument("--slots", type=int, help="Override the automatically discovered maximum number of slots")
    args = parser.parse_args()
    config = args.config.resolve()
    try:
        settings = WindowSettings.from_file(config)
        step = settings.step_seconds if args.step is None else args.step
        positive = settings.positive_seconds if args.positive_seconds is None else args.positive_seconds
        if not isfinite(step) or step <= 0 or not isfinite(positive) or positive <= 0:
            raise ValueError("Step and positive horizon must be finite and positive")
        count = args.history_intervals
        if count is None:
            seconds = settings.history_seconds if args.history_seconds is None else args.history_seconds
            count = history_intervals(seconds, step)
        elif count <= 0:
            raise ValueError("History interval count must be positive")
    except ValueError as error:
        parser.error(str(error))
    with config.open("rb") as stream:
        configured_tables = tomllib.load(stream)["output"]["directory"]
    tables = args.tables_dir or (config.parent / configured_tables).resolve()
    output = args.output or PROJECT / "var" / "dataset" / "windows.parquet"
    build(tables, output, WindowDataset(step, count, positive, AnnotationCatalog(args.annotations_root)), args.slots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
