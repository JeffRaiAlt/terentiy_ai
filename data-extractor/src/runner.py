"""Extract people, poses and tracks from score videos into two Parquet tables."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from importlib import metadata
from pathlib import Path


SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent
SERVER_SOURCE = PROJECT.parent / "server" / "src"
sys.path.insert(0, str(SERVER_SOURCE))

from terentiy_server.config.settings import MlConfig, ServerSettings
from terentiy_server.domain.types import PoseProvider

from catalog import Clip, ClipCatalog, ExtractionSettings, file_sha256, fingerprint
from extraction import VideoExtractor
from parquet_store import ParquetStore, SCHEMA_VERSION


def _extractor_revision() -> str:
    server_package = SERVER_SOURCE / "terentiy_server"
    source_files = [
        *SOURCE.glob("*.py"), *server_package.joinpath("ml").rglob("*.py"),
        server_package / "config" / "settings.py",
    ]
    return fingerprint({path.relative_to(PROJECT.parent).as_posix(): file_sha256(path) for path in source_files})


def _runtime_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for distribution in ("av", "numpy", "opencv-python", "torch", "torchvision", "rfdetr", "ultralytics",
                         "onnxruntime-gpu", "onnxruntime"):
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _extraction_fingerprint(settings: ExtractionSettings, ml: MlConfig) -> str:
    if ml.pose.provider == PoseProvider.MEDIAPIPE:
        raise ValueError("The V1 Parquet schema requires a COCO keypoint provider")
    config = asdict(ml)
    config["rules_path"] = ml.rules_path.name
    config["person"]["weights"] = ml.person.weights.name
    config["pose"]["weights"] = ml.pose.weights.name
    config["pose"]["onnx_detector_weights"] = ml.pose.onnx_detector_weights.name
    effective = {
        "ml": config,
        "person_weights_sha256": file_sha256(ml.person.weights),
        "pose_weights_sha256": file_sha256(ml.pose.weights),
        "code_revision": _extractor_revision(),
        "rules_sha256": file_sha256(ml.rules_path),
        "timestamp_source": settings.timestamp_source,
        "jpeg_roundtrip": settings.jpeg_roundtrip,
        "fps_tolerance": settings.fps_tolerance,
        "runtime_versions": _runtime_versions(),
    }
    if ml.pose.provider == PoseProvider.ONNX_RTMPOSE:
        effective["pose_detector_weights_sha256"] = file_sha256(ml.pose.onnx_detector_weights)
    return fingerprint(effective)


def run(settings: ExtractionSettings, requested: list[str], *, device: str | None = None) -> Path:
    catalog = ClipCatalog(settings.sources)
    clips = catalog.select(requested)
    if not clips:
        raise ValueError("No clips in the configured manifests")
    ml = ServerSettings.from_file(settings.server_config).ml
    if device is not None:
        ml = replace(ml, device=device)
    extraction_fingerprint = _extraction_fingerprint(settings, ml)
    extraction_metadata = {
        "timestamp_source": settings.timestamp_source,
        "person_provider": ml.person.provider.value,
        "person_weights_file": ml.person.weights.name,
        "pose_provider": ml.pose.provider.value,
        "pose_weights_file": ml.pose.weights.name,
    }
    store = ParquetStore(PROJECT / "var" / "cache")
    extractor = None

    @contextmanager
    def open_video(clip: Clip) -> Iterator[tuple[float, Iterator[dict[str, object]]]]:
        nonlocal extractor
        if extractor is None:
            extractor = VideoExtractor(settings, ml)
        with extractor.open(clip) as video:
            yield video

    outputs = []
    for index, clip in enumerate(clips, 1):
        cache_key = fingerprint({
            "schema_version": SCHEMA_VERSION, "clip_key": clip.key,
            "manifest_video": [clip.fps, clip.n_frames, clip.width, clip.height],
            "video_sha256": file_sha256(clip.video_path),
            "extraction_fingerprint": extraction_fingerprint,
        })
        print(f"[{index}/{len(clips)}] {clip.key}", file=sys.stderr, flush=True)
        outputs.append(store.get_clip(cache_key, clip, extraction_metadata, open_video))
    return store.publish(settings.output_directory, outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config" / "V1" / "extractor.toml")
    parser.add_argument("--clip", action="append", default=[], help="Clip key or unique clip ID. Repeat to select more.")
    parser.add_argument("--clip-set", type=Path, help="Text file with one clip key or ID per line.")
    parser.add_argument("--device", help="Override the ML device from server.toml.")
    parser.add_argument("--output-dir", type=Path, help="Directory for the two tables. Default: data-extractor/tables.")
    arguments = parser.parse_args()
    requested = arguments.clip
    if arguments.clip_set is not None:
        clip_set = [
            line for line in (value.strip() for value in arguments.clip_set.read_text(encoding="utf-8-sig").splitlines())
            if line and not line.startswith("#")
        ]
        if not clip_set:
            parser.error("--clip-set contains no clip IDs")
        requested.extend(clip_set)
    settings = ExtractionSettings.from_file(arguments.config.resolve())
    if arguments.output_dir is not None:
        settings = replace(settings, output_directory=arguments.output_dir.resolve())
    destination = run(settings, requested, device=arguments.device)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
