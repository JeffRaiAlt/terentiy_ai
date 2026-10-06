"""Convert CVAT video XML tracks into evaluator presence CSV files."""

from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as element_tree
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cvat-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["clip_id"]: int(row["n_frames"]) for row in rows}


def presence_frames(xml_path: Path, n_frames: int) -> set[int]:
    root = element_tree.parse(xml_path).getroot()
    frames: set[int] = set()
    for track in root.findall("track"):
        if track.get("label") != "person":
            continue
        for box in track.findall("box"):
            if box.get("outside") == "0":
                frame = int(box.get("frame", "-1"))
                if not 0 <= frame < n_frames:
                    raise ValueError(f"Invalid frame {frame} in {xml_path}")
                frames.add(frame)
    return frames


def ranges(frames: set[int], n_frames: int) -> list[tuple[int, int | None, bool]]:
    result: list[tuple[int, int | None, bool]] = []
    start, current = 0, 0 in frames
    for frame in range(1, n_frames):
        present = frame in frames
        if present != current:
            result.append((start, frame, current))
            start, current = frame, present
    result.append((start, None, current))
    return result


def write_csv(path: Path, labels: list[tuple[int, int | None, bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("frame_from", "frame_to", "presence", "truncated", "comment"))
        writer.writeheader()
        for frame_from, frame_to, present in labels:
            writer.writerow({
                "frame_from": frame_from,
                "frame_to": "" if frame_to is None else frame_to,
                "presence": str(present).lower(),
                "truncated": "false",
                "comment": "CVAT track: person" if present else "CVAT: person is absent",
            })


def main() -> int:
    args = parse_arguments()
    for clip_id, n_frames in load_manifest(args.manifest).items():
        xml_path = args.cvat_directory / f"{clip_id}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"CVAT export not found: {xml_path}")
        output_path = args.output_directory / f"{clip_id}.csv"
        write_csv(output_path, ranges(presence_frames(xml_path, n_frames), n_frames))
        print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
