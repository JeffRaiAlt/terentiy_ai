"""Разложить видео и raw-аннотации из резервных архивов CVAT в score/data."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent

# Настройки запуска (аргументы командной строки могут их переопределить).
SOURCE = ROOT / "source_data"
OUTPUT = ROOT / "data"
OVERWRITE = True
CHECK = False


def digest(stream) -> str:
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=OVERWRITE, help="Заменять отличающиеся целевые файлы")
    parser.add_argument("--check", action=argparse.BooleanOptionalAction, default=CHECK, help="Проверить архивы и конфликты без записи")
    args = parser.parse_args()
    plans = []
    seen = {}
    archives = sorted(args.source.rglob("*.zip"))
    if not archives:
        parser.error(f"Нет ZIP-архивов: {args.source}")
    # Проверить весь набор до записи: конфликт не должен давать частичный импорт.
    for archive in archives:
        relative = archive.relative_to(args.source)
        if len(relative.parts) != 2 or relative.parts[0] not in {"adl", "fall"}:
            parser.error(f"Ожидается adl/<архив>.zip или fall/<архив>.zip: {relative}")
        with ZipFile(archive) as bundle:
            videos = [item for item in bundle.infolist() if not item.is_dir() and PurePosixPath(item.filename).suffix.lower() == ".mp4"]
            annotations = [item for item in bundle.infolist() if item.filename == "annotations.json"]
            if len(videos) != 1 or len(annotations) != 1:
                parser.error(f"{archive}: нужны ровно один MP4 и один annotations.json")
            video = videos[0]
            name = PurePosixPath(video.filename).name
            clip_id = PurePosixPath(name).stem
            if clip_id.casefold() in seen:
                parser.error(f"Повтор clip_id={clip_id}: {seen[clip_id.casefold()]} и {archive}")
            seen[clip_id.casefold()] = archive
            dataset = args.output / relative.parts[0]
            for member, target in ((video, dataset / "videos" / name), (annotations[0], dataset / "annotations" / f"{clip_id}.json")):
                write = True
                if target.exists():
                    with bundle.open(member) as source, target.open("rb") as existing:
                        write = digest(source) != digest(existing)
                    if write and not args.overwrite:
                        parser.error(f"Файл отличается: {target}. Для замены включите OVERWRITE или укажите --overwrite")
                plans.append((archive, member.filename, target, write))
    for archive, member, target, write in plans:
        if write and not args.check:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".importing")
            try:
                with ZipFile(archive) as bundle, bundle.open(member) as source, temporary.open("wb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        status = "CHECK" if args.check else "WRITE" if write else "UNCHANGED"
        print(f"[{status}] {target}")
    print(f"Archives: {len(archives)}, clips: {len(seen)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
