"""Remove one half of every video in a directory.

By default the script removes the left half and keeps the right half.  It is
intended for source videos that contain two side-by-side views.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


def crop_video(source: Path, destination: Path, keep_left: bool) -> None:
    """Write *source* with only its selected horizontal half to *destination*."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 2 or height < 1:
        capture.release()
        raise RuntimeError(f"Invalid video dimensions {width}x{height}: {source}")
    if fps <= 0:
        capture.release()
        raise RuntimeError(f"Invalid FPS ({fps}) in: {source}")

    # H.264/MP4 encoders normally require an even frame width.
    half_width = (width // 2) // 2 * 2
    if half_width == 0:
        capture.release()
        raise RuntimeError(f"Video is too narrow to crop: {source}")

    start_x = 0 if keep_left else width - half_width
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (half_width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot create output video: {destination}")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame[:, start_x : start_x + half_width])
    finally:
        capture.release()
        writer.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep one horizontal half of every video in a directory."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=Path("raw_video"),
        help="directory with source videos (default: raw_video)",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=Path("raw_video/cropped"),
        help="directory for cropped MP4 files (default: raw_video/cropped)",
    )
    parser.add_argument(
        "--keep-left",
        action="store_true",
        help="keep the left half instead of the right half",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    videos = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise SystemExit(f"No supported videos found in: {args.input_dir}")

    for source in videos:
        destination = args.output_dir / f"{source.stem}_cropped.mp4"
        crop_video(source, destination, keep_left=args.keep_left)
        print(f"{source.name} -> {destination}")


if __name__ == "__main__":
    main()
