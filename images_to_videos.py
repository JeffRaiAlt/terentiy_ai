"""Build one MP4 video from every numbered PNG sequence in a directory."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


FRAME_NAME = re.compile(r"^(?P<prefix>.+?)(?P<number>\d+)\.png$", re.IGNORECASE)


@dataclass(frozen=True)
class ImageSequence:
    directory: Path
    prefix: str
    digits: int
    first_number: int
    frames: int

    @property
    def pattern(self) -> Path:
        return self.directory / f"{self.prefix}%0{self.digits}d.png"

    @property
    def video_name(self) -> str:
        # Dataset directories use names such as fall-01-cam0-rgb.  The output
        # should retain the camera name but omit the image-format suffix.
        stem = self.directory.name.removesuffix("-rgb")
        return f"{stem}.mp4"


def discover_sequence(directory: Path) -> ImageSequence:
    """Validate and describe the only consecutive PNG sequence in *directory*."""
    groups: dict[tuple[str, int], list[int]] = {}
    for image in directory.iterdir():
        if not image.is_file():
            continue
        match = FRAME_NAME.match(image.name)
        if match is None:
            continue
        number = match.group("number")
        groups.setdefault((match.group("prefix"), len(number)), []).append(int(number))

    if not groups:
        raise ValueError(f"No numbered PNG files in: {directory}")
    if len(groups) != 1:
        labels = ", ".join(f"{prefix}%0{digits}d" for prefix, digits in groups)
        raise ValueError(f"Several PNG sequences in {directory}: {labels}")

    (prefix, digits), numbers = groups.popitem()
    numbers.sort()
    expected = list(range(numbers[0], numbers[-1] + 1))
    if numbers != expected:
        missing = sorted(set(expected) - set(numbers))
        preview = ", ".join(map(str, missing[:10]))
        suffix = "…" if len(missing) > 10 else ""
        raise ValueError(f"Missing frame numbers in {directory}: {preview}{suffix}")
    return ImageSequence(directory, prefix, digits, numbers[0], len(numbers))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one H.264 MP4 from each subdirectory of numbered PNG images."
    )
    parser.add_argument("input_dir", nargs="?", type=Path, default=Path("row_video2"))
    parser.add_argument("output_dir", nargs="?", type=Path, default=Path("raw_video2"))
    parser.add_argument("--fps", type=float, default=25.0, help="output frame rate (default: 25)")
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg executable or full path to ffmpeg.exe (default: ffmpeg)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing MP4 files")
    parser.add_argument("--dry-run", action="store_true", help="validate sequences and print output paths only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be greater than zero")
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    directories = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not directories:
        raise SystemExit(f"No subdirectories found in: {args.input_dir}")
    sequences = [discover_sequence(directory) for directory in directories]

    executable = shutil.which(args.ffmpeg) or (args.ffmpeg if Path(args.ffmpeg).is_file() else None)
    if executable is None and not args.dry_run:
        raise SystemExit(
            f"ffmpeg was not found: {args.ffmpeg}. Add it to PATH or pass --ffmpeg C:\\path\\to\\ffmpeg.exe"
        )

    for sequence in sequences:
        output = args.output_dir / sequence.video_name
        if output.exists() and not args.overwrite:
            print(f"SKIP {output} (already exists; use --overwrite)")
            continue
        print(f"{sequence.directory.name}: {sequence.frames} frames -> {output}")
        if args.dry_run:
            continue

        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(executable), "-hide_banner", "-loglevel", "warning",
            "-y" if args.overwrite else "-n",
            "-framerate", str(args.fps),
            "-start_number", str(sequence.first_number),
            "-i", str(sequence.pattern),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
