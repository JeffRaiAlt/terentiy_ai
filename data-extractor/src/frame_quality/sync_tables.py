"""Validate a copied score export and rebuild its clip and frame tables."""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterator
from math import isclose, isfinite
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = Path(__file__).resolve().parents[1]
EXTRACTOR = SOURCE.parent
sys.path.insert(0, str(SOURCE))

sys.path.insert(0, str(EXTRACTOR.parent / "server" / "src"))
sys.path.insert(0, str(EXTRACTOR.parent / "tools"))

from catalog import ClipCatalog, ExtractionSettings
from dataset.statistics_report import REPORT, write_report
from dataset_validation import run_validation, validate_synced
from frame_quality.metrics import QualitySettings
from frame_quality.runner import publish_tables, run as calculate_quality
from parquet_store import CLIP_SCHEMA, SCHEMA_VERSION


OBSERVATIONS = "observations.parquet"
FRAMES = "frames.parquet"
CLIPS = "clips.parquet"
FRAME_KEY = ("clip_key", "frame_index")
OBSERVATION_KEY = (*FRAME_KEY, "observation_index")
TRACK_KEY = (*FRAME_KEY, "track_id")
STATE_KEY = (*TRACK_KEY, "track_report_index")
RULE_KEY = (*STATE_KEY, "counterfactual", "rule_index")
ATTEMPT_KEY = (*OBSERVATION_KEY, "attempt_index")
PROVENANCE = ("timestamp_source", "person_provider", "person_weights_file", "pose_provider", "pose_weights_file")


class ScoreExport:
    def __init__(self, tables: Path) -> None:
        self.tables = tables
        with pq.ParquetFile(tables / OBSERVATIONS) as source:
            metadata = source.schema_arrow.metadata or {}
        missing = [name for name in PROVENANCE if not metadata.get(name.encode())]
        if missing:
            raise ValueError(f"Missing score metadata in {OBSERVATIONS}: {', '.join(missing)}")
        self.provenance = {name: metadata[name.encode()].decode() for name in PROVENANCE}
        if self.provenance["timestamp_source"] != "frame_index_fps":
            raise ValueError("Expected a score export using frame_index_fps")

        self.frames: dict[tuple[str, int], float] = {}
        self.observations: dict[tuple, int | None] = {}
        self.tracks: set[tuple[str, int]] = set()
        for *key, track, time in self.rows("observations", (*OBSERVATION_KEY, "track_id", "timestamp_seconds")):
            frame = tuple(key[:2])
            if tuple(key) in self.observations:
                raise ValueError(f"Duplicate observation key: {key}")
            if time is None or not isfinite(time) or self.frames.setdefault(frame, time) != time:
                raise ValueError(f"Inconsistent timestamp for {frame}")
            self.observations[tuple(key)] = track
            if track is not None:
                self.tracks.add((key[0], track))
        if not self.frames:
            raise ValueError("No source frames in observations.parquet")

    def rows(self, name: str, fields: tuple[str, ...]) -> Iterator[tuple]:
        with pq.ParquetFile(self.tables / f"{name}.parquet") as source:
            metadata = source.schema_arrow.metadata or {}
            missing = set(fields) - set(source.schema_arrow.names)
            if missing:
                raise ValueError(f"{name}.parquet: missing columns {', '.join(sorted(missing))}")
            for key, value in self.provenance.items():
                if metadata.get(key.encode()) != value.encode():
                    raise ValueError(f"{name}.parquet: metadata mismatch for {key}")
            for batch in source.iter_batches(columns=list(fields)):
                if batch.schema.names != list(fields):
                    raise ValueError(f"{name}.parquet: expected columns {fields}, got {batch.schema.names}")
                yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)

    def trace_rows(self, name: str, fields: tuple[str, ...]) -> Iterator[tuple]:
        for *key, time in self.rows(name, (*fields, "timestamp_seconds")):
            if tuple(key[:2]) not in self.frames or time != self.frames[tuple(key[:2])]:
                raise ValueError(f"{name}.parquet: frame or timestamp does not match observations: {key[:2]}")
            yield tuple(key)

    def validate_trace(self) -> None:
        attempts = set()
        for key in self.trace_rows("pose_attempts", ATTEMPT_KEY):
            if key[:-1] not in self.observations or key in attempts:
                raise ValueError(f"Unmatched or duplicate pose attempt: {key}")
            attempts.add(key)
        for key in self.trace_rows("pose_attempt_reasons", ATTEMPT_KEY):
            if key not in attempts:
                raise ValueError(f"Pose attempt reason has no matching attempt: {key}")

        for clip, frame, track, index in self.trace_rows("track_events", (*TRACK_KEY, "observation_index")):
            if (clip, track) not in self.tracks:
                raise ValueError(f"Unknown track in track_events: {(clip, track)}")
            if index is not None and self.observations.get((clip, frame, index)) != track:
                raise ValueError(f"Track event does not match its observation: {(clip, frame, index)}")
        states = set()
        for key in self.trace_rows("track_states", STATE_KEY):
            if (key[0], key[2]) not in self.tracks or key in states:
                raise ValueError(f"Unknown track or duplicate report in track_states: {key}")
            states.add(key)
        rules = set()
        for key in self.trace_rows("rule_results", RULE_KEY):
            if key[:-2] not in states or key in rules:
                raise ValueError(f"Unmatched or duplicate rule result: {key}")
            rules.add(key)
        for key in self.trace_rows("rule_measurements", RULE_KEY):
            if key not in rules:
                raise ValueError(f"Rule measurement has no matching result: {key}")

    def clip_rows(self, catalog: ClipCatalog, fps_tolerance: float) -> list[dict]:
        indices: dict[str, list[int]] = defaultdict(list)
        for clip_key, index in self.frames:
            indices[clip_key].append(index)
        rows = []
        for key, frames in indices.items():
            clip = catalog.clips.get(key)
            if clip is None:
                raise ValueError(f"{key}: not present in the configured manifests")
            if sorted(frames) != list(range(clip.n_frames)):
                raise ValueError(f"{key}: observed frame indices do not match the manifest")
            last_frame = clip.n_frames - 1
            last_time = self.frames[key, last_frame]
            if last_frame and last_time <= 0:
                raise ValueError(f"{key}: invalid final timestamp")
            fps = last_frame / last_time if last_frame else clip.fps
            if abs(fps - clip.fps) > fps_tolerance or any(
                not isclose(self.frames[key, index], index / fps, rel_tol=0, abs_tol=1e-8) for index in frames
            ):
                raise ValueError(f"{key}: timestamps do not match the expected frame-index timeline")
            rows.append({
                **clip.metadata, **self.provenance, "schema_version": SCHEMA_VERSION,
                "clip_key": key, "dataset": clip.dataset, "clip_id": clip.clip_id, "video_file": clip.video_file,
                "fps": fps, "n_frames": clip.n_frames, "width": clip.width, "height": clip.height,
            })
        return rows


def sync(settings: ExtractionSettings, quality: QualitySettings, tables: Path, config: Path) -> None:
    lock = tables / ".publish.lock"
    with lock.open("x"):
        pass
    try:
        with TemporaryDirectory(dir=tables, prefix=".sync-") as temporary:
            stage = Path(temporary)

            def validate_build(report: dict) -> None:
                exported = ScoreExport(tables)
                clips = exported.clip_rows(ClipCatalog(settings.sources), settings.fps_tolerance)
                exported.validate_trace()
                print(
                    f"Validated {len(clips)} clips, {len(exported.frames)} frames and "
                    f"{len(exported.observations)} observations.", flush=True,
                )
                pq.write_table(pa.Table.from_pylist(clips, schema=CLIP_SCHEMA), stage / CLIPS)
                copy2(tables / OBSERVATIONS, stage / OBSERVATIONS)
                calculate_quality(settings, quality, stage)
                validate_synced(tables, stage, config, report, staged=True)
                write_report(stage, config)

            run_validation("synced", tables / "validation.json", validate_build)
            publish_tables(stage, tables, (CLIPS, FRAMES, OBSERVATIONS, REPORT))
    finally:
        lock.unlink()
    print(f"Updated {CLIPS}, {FRAMES} and bbox quality in {OBSERVATIONS}: {tables}", flush=True)
    print(f"Window selection statistics: {tables / REPORT}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXTRACTOR / "config" / "V1" / "extractor.toml")
    parser.add_argument("--tables-dir", type=Path, help="Directory containing the copied score Parquet tables")
    args = parser.parse_args()
    config = args.config.resolve()
    settings = ExtractionSettings.from_file(config)
    with config.open("rb") as stream:
        quality = QualitySettings(**tomllib.load(stream).get("frame_quality", {}))
    sync(settings, quality, (args.tables_dir or settings.output_directory).resolve(), config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
