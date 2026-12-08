"""Input configuration and the manifest catalogue."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


CLIP_METADATA = (
    "source_id", "apartment_id", "room_id", "person_id", "camera_setup_id",
    "capture_mode", "lighting", "distance", "occlusion", "distractors", "people",
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Source:
    dataset: str
    manifest: Path
    videos_directory: Path


@dataclass(frozen=True)
class ExtractionSettings:
    server_config: Path
    sources: tuple[Source, ...]
    output_directory: Path
    fps_tolerance: float
    timestamp_source: str
    jpeg_roundtrip: bool

    @classmethod
    def from_file(cls, path: Path) -> ExtractionSettings:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
        extraction = config["extraction"]
        sources = tuple(
            Source(entry["dataset"], (path.parent / entry["manifest"]).resolve(),
                   (path.parent / entry["videos_directory"]).resolve())
            for entry in extraction["sources"]
        )
        if not sources or len({source.dataset for source in sources}) != len(sources):
            raise ValueError("Configure at least one source with a unique dataset name")
        if any(not source.dataset or "/" in source.dataset for source in sources):
            raise ValueError("Dataset names must be non-empty and cannot contain '/'")
        if extraction["frame_selection"] != "every_source_frame":
            raise ValueError("Only every_source_frame is supported")
        timestamp_source = extraction["timestamp_source"]
        if timestamp_source not in {"container_pts", "frame_index_fps"}:
            raise ValueError(f"Unsupported timestamp_source: {timestamp_source}")
        tolerance = float(config["validation"]["fps_tolerance"])
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("fps_tolerance must be finite and non-negative")
        jpeg_roundtrip = extraction["jpeg_roundtrip"]
        if not isinstance(jpeg_roundtrip, bool):
            raise ValueError("jpeg_roundtrip must be a boolean")
        return cls(
            (path.parent / extraction["server_config"]).resolve(), sources,
            (path.parent / config["output"]["directory"]).resolve(),
            tolerance, timestamp_source, jpeg_roundtrip,
        )


@dataclass(frozen=True)
class Clip:
    dataset: str
    clip_id: str
    video_file: str
    videos_directory: Path
    fps: float
    n_frames: int
    width: int
    height: int
    metadata: dict[str, str | None]

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.clip_id}"

    @property
    def video_path(self) -> Path:
        path = (self.videos_directory / self.video_file).resolve()
        if not path.is_relative_to(self.videos_directory):
            raise ValueError(f"{self.key}: video_file lies outside videos_directory")
        return path


class ClipCatalog:
    def __init__(self, sources: tuple[Source, ...]) -> None:
        self.clips: dict[str, Clip] = {}
        for source in sources:
            with source.manifest.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                required = {"clip_id", "video_file", "fps", "n_frames", "width", "height"}
                if not required.issubset(reader.fieldnames or ()):
                    raise ValueError(f"Missing required columns in {source.manifest}")
                for row in reader:
                    clip_id = (row["clip_id"] or "").strip()
                    video_file = (row["video_file"] or "").strip()
                    if not clip_id or "/" in clip_id or not video_file:
                        raise ValueError(f"Invalid clip_id or video_file in {source.manifest}:{reader.line_num}")
                    clip = Clip(
                        source.dataset, clip_id, video_file, source.videos_directory,
                        float(row["fps"]), int(row["n_frames"]), int(row["width"]), int(row["height"]),
                        {name: (row.get(name) or "").strip() or None for name in CLIP_METADATA},
                    )
                    if not math.isfinite(clip.fps) or min(clip.fps, clip.n_frames, clip.width, clip.height) <= 0:
                        raise ValueError(f"{clip.key}: fps, n_frames, width and height must be positive")
                    if clip.key in self.clips:
                        raise ValueError(f"Duplicate clip key: {clip.key}")
                    self.clips[clip.key] = clip

    def select(self, requested: list[str]) -> list[Clip]:
        if not requested:
            return list(self.clips.values())
        selected: dict[str, Clip] = {}
        for name in requested:
            matches = [self.clips[name]] if name in self.clips else [
                clip for clip in self.clips.values() if clip.clip_id == name
            ]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous clip {name!r}. Use dataset/clip_id.")
            clip = matches[0]
            if clip.key in selected:
                raise ValueError(f"Duplicate requested clip: {clip.key}")
            selected[clip.key] = clip
        return list(selected.values())
