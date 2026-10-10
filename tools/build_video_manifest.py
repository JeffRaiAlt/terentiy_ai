"""Перекодирует ролики и создаёт CSV-манифест с их точными параметрами.

Настройте константы ниже при необходимости, затем запустите из корня проекта:
    py -3 tools/build_video_manifest.py
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path


# Все изменяемые настройки находятся здесь.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "tools" / "videos"
OUTPUT_DIR = PROJECT_ROOT / "tools" / "out_videos"
OUTPUT_FILE_NAME = "manifest.csv"
TRANSCODE_VIDEOS = True
FFPROBE_EXE = Path(r"C:\Tools\ffmpeg\bin\ffprobe.exe")
FFMPEG_EXE = Path(r"C:\Tools\ffmpeg\bin\ffmpeg.exe")
INPUT_EXTENSIONS = {".avi", ".mp4"}
TARGET_WIDTH = 640
TARGET_HEIGHT = 480
OVERWRITE_EXISTING_OUTPUT = False
# None сохраняет исходную частоту кадров. Задайте, например, 25, только если
# необходим новый набор разметки для изменённой временной шкалы.
TARGET_FPS: float | None = None

CSV_COLUMNS = [
    "clip_id",
    "video_file",
    "fps",
    "n_frames",
    "lighting",
    "pose",
    "distance",
    "occlusion",
    "distractors",
    "people",
    "room",
]


def read_video_metadata(video_path: Path) -> tuple[float, int]:
    """Возвращает фактические FPS и число декодированных кадров видеопотока."""
    command = [
        str(FFPROBE_EXE),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=avg_frame_rate,nb_read_frames",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    values = result.stdout.splitlines()
    if len(values) != 2 or "N/A" in values:
        raise RuntimeError(f"ffprobe не вернул FPS и число кадров: {values!r}")
    numerator, denominator = values[0].split("/", maxsplit=1)
    fps = float(numerator) / float(denominator)
    return fps, int(values[1])


def transcode(source_path: Path, output_path: Path) -> None:
    """Увеличивает 4:3-кадр без изменения FPS и кодирует без потерь."""
    fps_filter = [] if TARGET_FPS is None else ["-r", str(TARGET_FPS)]
    command = [
        str(FFMPEG_EXE), "-y", "-i", str(source_path), "-an",
        "-vf", f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=neighbor",
        *fps_filter,
        "-c:v", "libx264rgb", "-crf", "0", "-preset", "medium",
        "-pix_fmt", "rgb24", str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg не смог обработать {source_path}: {result.stderr}")


def is_target_video(video_path: Path) -> bool:
    """Проверяет, что ранее созданный MP4 уже имеет целевое разрешение."""
    command = [
        str(FFPROBE_EXE), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of",
        "csv=p=0", str(video_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == f"{TARGET_WIDTH},{TARGET_HEIGHT}"


def main() -> None:
    if not FFPROBE_EXE.is_file():
        raise FileNotFoundError(f"ffprobe.exe не найден: {FFPROBE_EXE}")
    if TRANSCODE_VIDEOS and not FFMPEG_EXE.is_file():
        raise FileNotFoundError(f"ffmpeg.exe не найден: {FFMPEG_EXE}")
    if not INPUT_DIR.is_dir():
        raise NotADirectoryError(f"Входной каталог не найден: {INPUT_DIR}")

    video_files = sorted(
        path for path in INPUT_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in INPUT_EXTENSIONS
    )
    if not video_files:
        raise FileNotFoundError(f"В каталоге нет файлов *{VIDEO_EXTENSION}: {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / OUTPUT_FILE_NAME

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for video_path in video_files:
            output_video_path = OUTPUT_DIR / f"{video_path.stem}.mp4"
            already_converted = output_video_path.is_file() and is_target_video(output_video_path)
            if TRANSCODE_VIDEOS and (OVERWRITE_EXISTING_OUTPUT or not already_converted):
                transcode(video_path, output_video_path)
            elif not output_video_path.is_file():
                raise FileNotFoundError(f"Нет выходного MP4: {output_video_path}")
            fps, n_frames = read_video_metadata(output_video_path)
            writer.writerow(
                {
                    "clip_id": video_path.stem,
                    "video_file": output_video_path.name,
                    "fps": f"{fps:.6f}",
                    "n_frames": n_frames,
                }
            )
            print(f"{video_path.name} -> {output_video_path.name}: {fps:.6f} FPS, {n_frames} кадров")

    print(f"Создан файл: {output_path}")


if __name__ == "__main__":
    main()
