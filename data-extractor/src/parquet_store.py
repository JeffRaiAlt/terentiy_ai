"""Typed Parquet output and atomic publication of completed extracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import ContextManager

import pyarrow as pa
import pyarrow.parquet as pq

from terentiy_server.ml.providers import COCO_KEYPOINT_NAMES

from catalog import CLIP_METADATA, Clip


SCHEMA_VERSION = 3
OBSERVATIONS = "observations.parquet"
CLIPS = "clips.parquet"
STRING, INT, FLOAT, BOOL = pa.string(), pa.int64(), pa.float64(), pa.bool_()

OBSERVATION_SCHEMA = pa.schema([
    pa.field("clip_key", STRING, nullable=False),
    pa.field("frame_index", INT, nullable=False),
    pa.field("observation_index", INT, nullable=False),
    pa.field("timestamp_seconds", FLOAT, nullable=False),
    pa.field("frame_detection_count", INT, nullable=False),
    pa.field("frame_pose_count", INT, nullable=False),
    *[pa.field(f"bbox_{axis}_{bound}", FLOAT) for bound in ("min", "max") for axis in ("x", "y")],
    pa.field("person_confidence", FLOAT),
    pa.field("pose_present", BOOL, nullable=False),
    pa.field("pose_confidence", FLOAT),
    pa.field("pose_crop_rotation_deg", INT),
    pa.field("keypoint_count", INT, nullable=False),
    pa.field("track_id", INT),
    pa.field("track_match_method", STRING),
    pa.field("seconds_since_previous_track_pose", FLOAT),
    *[pa.field(f"{point}_{field}", FLOAT)
      for point in COCO_KEYPOINT_NAMES for field in ("x", "y", "confidence")],
])

CLIP_SCHEMA = pa.schema([
    pa.field("clip_key", STRING, nullable=False),
    pa.field("schema_version", INT, nullable=False),
    pa.field("dataset", STRING, nullable=False),
    pa.field("clip_id", STRING, nullable=False),
    pa.field("video_file", STRING, nullable=False),
    *[pa.field(name, STRING) for name in CLIP_METADATA],
    pa.field("fps", FLOAT, nullable=False),
    pa.field("timestamp_source", STRING, nullable=False),
    *[pa.field(name, INT, nullable=False) for name in ("n_frames", "width", "height")],
    *[pa.field(name, STRING, nullable=False) for name in (
        "person_provider", "person_weights_file", "pose_provider", "pose_weights_file",
    )],
])


@contextmanager
def _staging_directory(destination: Path) -> Iterator[Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".staging-") as temporary:
        stage = Path(temporary) / "tables"
        stage.mkdir()
        yield stage
        _read_clips(stage)
        try:
            stage.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            # Another process may have published this content-addressed result.
            _read_clips(destination)


def _read_clips(directory: Path) -> list[dict[str, object]]:
    table = pq.read_table(directory / CLIPS)
    with pq.ParquetFile(directory / OBSERVATIONS) as observations:
        if not table.schema.equals(CLIP_SCHEMA) or not observations.schema_arrow.equals(OBSERVATION_SCHEMA):
            raise ValueError(f"Unexpected Parquet schema in {directory}")
        rows = table.to_pylist()
        keys = {row["clip_key"] for row in rows}
        if not keys or len(keys) != len(rows) or observations.metadata.num_rows < sum(row["n_frames"] for row in rows):
            raise ValueError(f"Incomplete extraction in {directory}")
    return rows


class ParquetStore:
    def __init__(self, cache_directory: Path) -> None:
        self.cache_directory = cache_directory

    def get_clip(
        self, cache_key: str, clip: Clip, provenance: dict[str, object],
        open_video: Callable[[Clip], ContextManager[tuple[float, Iterator[dict[str, object]]]]],
    ) -> tuple[Path, dict[str, object]]:
        destination = self.cache_directory / cache_key
        if not destination.exists():
            with _staging_directory(destination) as stage, open_video(clip) as (fps, rows):
                with pq.ParquetWriter(stage / OBSERVATIONS, OBSERVATION_SCHEMA) as writer:
                    batch = []
                    for row in rows:
                        batch.append(row)
                        if len(batch) == 4096:
                            writer.write_table(pa.Table.from_pylist(batch, schema=OBSERVATION_SCHEMA))
                            batch.clear()
                    if batch:
                        writer.write_table(pa.Table.from_pylist(batch, schema=OBSERVATION_SCHEMA))
                clip_row = {
                    **provenance, **clip.metadata, "schema_version": SCHEMA_VERSION,
                    "clip_key": clip.key, "dataset": clip.dataset, "clip_id": clip.clip_id,
                    "video_file": clip.video_file, "fps": fps, "n_frames": clip.n_frames,
                    "width": clip.width, "height": clip.height,
                }
                pq.write_table(pa.Table.from_pylist([clip_row], schema=CLIP_SCHEMA), stage / CLIPS)
        rows = _read_clips(destination)
        if len(rows) != 1 or rows[0]["clip_key"] != clip.key:
            raise ValueError(f"Unexpected cached clip at {destination}: expected {clip.key}")
        return destination, {**rows[0], **clip.metadata, "video_file": clip.video_file}

    def publish(self, destination: Path, clips: list[tuple[Path, dict[str, object]]]) -> Path:
        clip_rows = [row for _, row in clips]
        destination.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination, prefix=".staging-") as temporary:
            stage = Path(temporary)
            with pq.ParquetWriter(stage / OBSERVATIONS, OBSERVATION_SCHEMA) as writer:
                for cached, _ in clips:
                    with pq.ParquetFile(cached / OBSERVATIONS) as source:
                        for batch in source.iter_batches(batch_size=4096):
                            writer.write_batch(batch)
            pq.write_table(pa.Table.from_pylist(clip_rows, schema=CLIP_SCHEMA), stage / CLIPS)
            if _read_clips(stage) != clip_rows:
                raise ValueError(f"Unexpected clip metadata for {destination}")
            self._replace_tables(stage, destination)
        return destination

    @staticmethod
    def _replace_tables(stage: Path, destination: Path) -> None:
        lock = destination / ".publish.lock"
        with lock.open("x"):
            pass
        try:
            files = (OBSERVATIONS, CLIPS)
            backup = stage / "previous"
            backup.mkdir()
            for name in files:
                if (destination / name).exists():
                    copy2(destination / name, backup / name)
            replaced = []
            try:
                for name in files:
                    (stage / name).replace(destination / name)
                    replaced.append(name)
            except OSError:
                for name in reversed(replaced):
                    if (backup / name).exists():
                        (backup / name).replace(destination / name)
                    else:
                        (destination / name).unlink()
                raise
        finally:
            lock.unlink()
