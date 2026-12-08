"""Summarize the synchronized dataset for choosing a time step in seconds."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

SOURCE = Path(__file__).resolve().parents[1]
PROJECT = SOURCE.parent
sys.path.insert(0, str(SOURCE))

from dataset.settings import WindowSettings, complete_slots, history_intervals


REPORT = "window_stats.json"


def distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    cuts = quantiles(values, n=10, method="inclusive") if len(values) > 1 else [values[0]] * 9
    return {
        "count": len(values), "min": round(min(values), 4), "p10": round(cuts[0], 4),
        "p50": round(cuts[4], 4), "p90": round(cuts[8], 4), "max": round(max(values), 4),
    }


def _fall_phases(
    config: Path, clips: dict[str, dict], times: dict[str, dict[int, float]],
) -> tuple[list[tuple[str, float, float]], int]:
    with config.open("rb") as stream:
        sources = tomllib.load(stream)["extraction"]["sources"]
    action_catalogs = {}
    for source in sources:
        manifest = (config.parent / source["manifest"]).resolve()
        actions = (config.parent / source["actions_file"]).resolve() if "actions_file" in source else (
            manifest.parent / "actions.json"
        )
        if actions.is_file():
            action_catalogs[source["dataset"]] = json.loads(actions.read_text(encoding="utf-8-sig"))["clips"]
    events = []
    missing = 0
    for key, clip in clips.items():
        entry = action_catalogs.get(clip["dataset"], {}).get(clip["clip_id"], {})
        usable = False
        for action in entry.get("actions", ()):
            if action["action"] != "fall":
                continue
            start = times[key].get(action.get("start_action_frame"))
            touch = times[key].get(action.get("touch_floor_frame"))
            if start is not None and touch is not None and start < touch:
                events.append((key, start, touch))
                usable = True
        missing += int(clip["dataset"] == "fall" and not usable)
    return events, missing


def _grid(step: float, configured: WindowSettings, durations: dict[str, float],
          events: list[tuple[str, float, float]], fps: list[float]) -> dict:
    slots = {clip: complete_slots(duration, step) for clip, duration in durations.items()}
    maximum = max(slots.values())
    actual = sum(slots.values())
    capacity = len(slots) * maximum
    changed_falls = 0
    covered_falls = 0
    for clip, start, touch in events:
        cutoffs = [round(i * step, 12) for i in range(1, slots[clip] + 1)]
        changed_falls += int(any(start < end <= touch for end in cutoffs))
        covered_falls += int(any(touch < end <= touch + configured.positive_seconds for end in cutoffs))
    return {
        "step_seconds": step,
        "source_frames_per_step": distribution([rate * step for rate in fps]),
        "slots_per_clip": distribution(list(slots.values())),
        "total_real_clip_slots": actual,
        "clip_slots_without_decision": sum(count == 0 for count in slots.values()),
        "padding_percent_if_all_clips_use_maximum": round(100 * (capacity - actual) / capacity, 2) if capacity else None,
        "falls_with_decision_between_start_and_touch": changed_falls,
        "falls_with_decision_in_positive_horizon": covered_falls,
    }


def build_report(tables: Path, config: Path) -> dict:
    configured = WindowSettings.from_file(config)
    clip_columns = ["clip_key", "dataset", "clip_id", "fps", "n_frames"]
    records = pq.read_table(tables / "clips.parquet", columns=clip_columns).to_pylist()
    clips = {row["clip_key"]: row for row in records}
    if not clips or len(clips) != len(records):
        raise ValueError("Expected unique clip keys in clips.parquet")
    times: dict[str, dict[int, float]] = defaultdict(dict)
    keys = ["clip_key", "frame_index", "timestamp_seconds"]
    for row in pq.read_table(tables / "observations.parquet", columns=keys).to_pylist():
        times[row["clip_key"]][row["frame_index"]] = row["timestamp_seconds"]
    if set(clips) != set(times):
        raise ValueError("clips.parquet and observations.parquet cover different clips")
    durations = {}
    grouped = defaultdict(list)
    for key, clip in clips.items():
        if len(times[key]) != clip["n_frames"] or clip["n_frames"] - 1 not in times[key]:
            raise ValueError(f"{key}: frame count mismatch")
        duration = times[key][clip["n_frames"] - 1] + 1 / clip["fps"]
        durations[key] = duration
        grouped[clip["dataset"]].append(duration)
    events, missing = _fall_phases(config, clips, times)
    fps = [row["fps"] for row in clips.values()]
    longest = max(durations, key=durations.get)
    return {
        "configured": {
            "step_seconds": configured.step_seconds, "history_seconds": configured.history_seconds,
            "history_intervals": history_intervals(configured.history_seconds, configured.step_seconds),
            "positive_seconds": configured.positive_seconds,
            "max_slots_per_track": complete_slots(durations[longest], configured.step_seconds),
        },
        "clip_duration_seconds": distribution(list(durations.values())),
        "clip_duration_seconds_by_dataset": {name: distribution(values) for name, values in sorted(grouped.items())},
        "longest_clip": {"clip_key": longest, "duration_seconds": round(durations[longest], 4)},
        "falls": {
            "clips_without_usable_fall_phases": missing,
            "start_to_touch_seconds": distribution([touch - start for _, start, touch in events]),
            "touch_to_clip_end_seconds": distribution([durations[clip] - touch for clip, _, touch in events]),
        },
        "candidate_grids": [
            _grid(step, configured, durations, events, fps)
            for step in sorted(set(configured.candidate_steps_seconds) | {configured.step_seconds})
        ],
    }


def write_report(tables: Path, config: Path) -> Path:
    report = build_report(tables, config)
    destination = tables / REPORT
    with TemporaryDirectory(dir=tables, prefix=".window-stats-") as temporary:
        staged = Path(temporary) / REPORT
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config/V1/extractor.toml")
    parser.add_argument("--tables-dir", type=Path)
    args = parser.parse_args()
    config = args.config.resolve()
    with config.open("rb") as stream:
        configured_tables = tomllib.load(stream)["output"]["directory"]
    print(write_report(args.tables_dir or (config.parent / configured_tables).resolve(), config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
