"""Recalculate frame quality and FAST density inside saved person boxes."""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = Path(__file__).resolve().parents[1]
EXTRACTOR = SOURCE.parent
sys.path.insert(0, str(SOURCE))

from catalog import Clip, ClipCatalog, ExtractionSettings
from frame_quality.metrics import FrameQuality, QualitySettings


FRAME_SCHEMA = pa.schema([
    pa.field("clip_key", pa.string(), nullable=False),
    pa.field("frame_index", pa.int64(), nullable=False),
    *[pa.field(name, pa.float64(), nullable=False) for name in (
        "sharpness_laplacian_var", "brightness_mean", "contrast_p95_p05",
        "dark_pixel_ratio", "bright_pixel_ratio",
    )],
])
BBOX_FIELDS = ("bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max")
BBOX_DENSITY = pa.field("bbox_fast_corner_density", pa.float64())


class FrameQualityExtractor:
    def __init__(self, configuration: QualitySettings, fps_tolerance: float) -> None:
        self.quality = FrameQuality(configuration)
        self.fps_tolerance = fps_tolerance

    def frames(self, clip: Clip) -> Iterator[tuple[int, np.ndarray]]:
        with av.open(str(clip.video_path)) as container:
            if not container.streams.video:
                raise ValueError(f"{clip.key}: no video stream")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 0)
            if fps <= 0 or abs(fps - clip.fps) > self.fps_tolerance:
                raise ValueError(f"{clip.key}: video FPS {fps} differs from manifest {clip.fps}")
            frame_count = 0
            for index, frame in enumerate(container.decode(stream)):
                if index >= clip.n_frames:
                    raise ValueError(f"{clip.key}: decoded more than {clip.n_frames} frames")
                if (frame.width, frame.height) != (clip.width, clip.height):
                    raise ValueError(f"{clip.key}: unexpected frame size at frame {index}")
                yield index, cv2.cvtColor(frame.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY)
                frame_count += 1
            if frame_count != clip.n_frames:
                raise ValueError(f"{clip.key}: decoded {frame_count} frames, expected {clip.n_frames}")

    def calculate(self, clip: Clip, observations: pa.Table) -> tuple[pa.Table, list[float | None]]:
        by_frame: dict[int, list[tuple[int, tuple]]] = {}
        for position, row in enumerate(observations.select(["frame_index", *BBOX_FIELDS]).to_pylist()):
            bbox = tuple(row[name] for name in BBOX_FIELDS)
            by_frame.setdefault(row["frame_index"], []).append((position, bbox))
        if set(by_frame) != set(range(clip.n_frames)):
            raise ValueError(f"{clip.key}: observations do not cover exactly the source frames")

        frame_rows = []
        density = [None] * observations.num_rows
        for index, gray in self.frames(clip):
            frame_rows.append({"clip_key": clip.key, "frame_index": index, **self.quality.measure(gray)})
            for position, bbox in by_frame[index]:
                density[position] = self.quality.bbox_fast_corner_density(gray, bbox)
        return pa.Table.from_pylist(frame_rows, schema=FRAME_SCHEMA), density


def publish_tables(stage: Path, destination: Path, names: tuple[str, ...]) -> None:
    """Replace only the named tables; the caller holds the publication lock."""
    backup = stage / "previous"
    backup.mkdir()
    for name in names:
        if (destination / name).exists():
            copy2(destination / name, backup / name)
    replaced = []
    try:
        for name in names:
            (stage / name).replace(destination / name)
            replaced.append(name)
    except OSError:
        for name in reversed(replaced):
            if (backup / name).exists():
                (backup / name).replace(destination / name)
            else:
                (destination / name).unlink()
        raise


def run(settings: ExtractionSettings, quality: QualitySettings, tables: Path) -> Path:
    clips_file = tables / "clips.parquet"
    observations_file = tables / "observations.parquet"
    if not clips_file.is_file() or not observations_file.is_file():
        raise FileNotFoundError(f"Run data-extractor first to create clips.parquet and observations.parquet in {tables}")
    catalog = ClipCatalog(settings.sources)
    destination = tables / "frames.parquet"
    extractor = FrameQualityExtractor(quality, settings.fps_tolerance)
    lock = tables / ".publish.lock"
    with lock.open("x"):
        pass
    try:
        saved = pq.read_table(clips_file, columns=["clip_key", "video_file", "fps", "n_frames", "width", "height"])
        keys = saved["clip_key"].to_pylist()
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(f"Expected unique clip keys in {clips_file}")
        clips = [catalog.clips[key] for key in keys]
        with TemporaryDirectory(dir=tables, prefix=".quality-") as temporary:
            staged = Path(temporary) / destination.name
            staged_observations = Path(temporary) / observations_file.name
            schema = FRAME_SCHEMA.with_metadata({
                b"quality_long_side_pixels": str(quality.long_side_pixels).encode(),
                b"quality_dark_threshold": str(quality.dark_threshold).encode(),
                b"quality_bright_threshold": str(quality.bright_threshold).encode(),
            })
            with pq.ParquetFile(observations_file) as source:
                observation_schema = source.schema_arrow
                observation_count = source.metadata.num_rows
            density_index = observation_schema.get_field_index(BBOX_DENSITY.name)
            if density_index < 0:
                observation_schema = observation_schema.append(BBOX_DENSITY)
            else:
                observation_schema = observation_schema.set(density_index, BBOX_DENSITY)
            observation_schema = observation_schema.with_metadata({
                **(observation_schema.metadata or {}),
                b"quality_fast_threshold": str(quality.fast_threshold).encode(),
                b"quality_bbox_long_side_pixels": str(quality.bbox_long_side_pixels).encode(),
                b"quality_bbox_min_side_pixels": str(quality.bbox_min_side_pixels).encode(),
            })
            written_observations = 0
            with (pq.ParquetWriter(staged, schema) as writer,
                  pq.ParquetWriter(staged_observations, observation_schema) as observation_writer):
                for index, (clip, row) in enumerate(zip(clips, saved.to_pylist(), strict=True), 1):
                    if (
                        (clip.video_file, clip.n_frames, clip.width, clip.height)
                        != (row["video_file"], row["n_frames"], row["width"], row["height"])
                        or abs(clip.fps - row["fps"]) > settings.fps_tolerance
                    ):
                        raise ValueError(f"{clip.key}: clips.parquet differs from the source manifest")
                    print(f"[{index}/{len(clips)}] {clip.key}", file=sys.stderr, flush=True)
                    observations = pq.read_table(observations_file, filters=[("clip_key", "=", clip.key)])
                    frames, density = extractor.calculate(clip, observations)
                    writer.write_table(frames, row_group_size=4096)
                    column = pa.array(density, type=BBOX_DENSITY.type)
                    if density_index < 0:
                        observations = observations.append_column(BBOX_DENSITY, column)
                    else:
                        observations = observations.set_column(density_index, BBOX_DENSITY, column)
                    observation_writer.write_table(observations, row_group_size=4096)
                    written_observations += observations.num_rows
            if written_observations != observation_count:
                raise ValueError("observations.parquet contains clips absent from clips.parquet")
            with pq.ParquetFile(staged) as output:
                if output.metadata.num_rows != sum(clip.n_frames for clip in clips):
                    raise ValueError("frames.parquet must contain one row per decoded frame")
            publish_tables(Path(temporary), tables, (destination.name, observations_file.name))
    finally:
        lock.unlink()
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXTRACTOR / "config" / "V1" / "extractor.toml")
    parser.add_argument("--tables-dir", type=Path, help="Directory containing the two existing Parquet tables")
    args = parser.parse_args()
    config = args.config.resolve()
    settings = ExtractionSettings.from_file(config)
    with config.open("rb") as stream:
        quality = QualitySettings(**tomllib.load(stream).get("frame_quality", {}))
    print(run(settings, quality, (args.tables_dir or settings.output_directory).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
