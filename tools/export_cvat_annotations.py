"""Выгрузить компактные исходные аннотации CVAT без кадров и видео.

Скрипт находит jobs автоматически: имя задачи CVAT должно совпадать с именем
MP4 в score/data/<dataset>/videos. Для каждого найденного ролика он сохраняет:

    score/data/<dataset>/annotations/<clip_id>.json

Пример:
    py -3 tools/export_cvat_annotations.py --host http://localhost:8080

Создайте Personal Access Token в CVAT: Profile -> Security. Его удобнее один
раз записать в переменную окружения CVAT_ACCESS_TOKEN, а не передавать в строке
команды.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "score" / "data"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://localhost:8080", help="Адрес CVAT")
    parser.add_argument("--dataset", choices=("fall", "adl", "all"), default="all")
    parser.add_argument("--token", help="CVAT Personal Access Token (иначе CVAT_ACCESS_TOKEN или запрос паролем)")
    parser.add_argument("--dry-run", action="store_true", help="Только показать соответствия job и роликов")
    parser.add_argument(
        "--include-not-completed", action="store_true",
        help="Также выгрузить jobs со статусом, отличным от Completed",
    )
    parser.add_argument("--overwrite", action="store_true", help="Заменить уже сохранённые JSON")
    parser.add_argument(
        "--log-file", type=Path, default=DATA_ROOT / "cvat_export.log",
        help="Файл подробного журнала",
    )
    return parser.parse_args()


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cvat_export")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


class CvatClient:
    def __init__(self, host: str, token: str) -> None:
        self.host = host.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    def get(self, path: str) -> object:
        request = Request(f"{self.host}{path}", headers=self.headers)
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"CVAT ответил {error.code} для {path}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Не удалось подключиться к CVAT {self.host}: {error.reason}") from error

    def list_all(self, endpoint: str) -> list[dict[str, object]]:
        page, result = 1, []
        while True:
            separator = "&" if "?" in endpoint else "?"
            payload = self.get(f"{endpoint}{separator}{urlencode({'page': page, 'page_size': 100})}")
            if isinstance(payload, list):
                return payload
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise RuntimeError(f"Неожиданный ответ CVAT для {endpoint}")
            result.extend(payload["results"])
            if not payload.get("next"):
                return result
            page += 1


def expected_clips(dataset_names: tuple[str, ...]) -> dict[str, str]:
    result: dict[str, str] = {}
    for dataset in dataset_names:
        for video in (DATA_ROOT / dataset / "videos").glob("*.mp4"):
            if video.stem in result:
                raise ValueError(f"Одинаковый clip_id в разных наборах: {video.stem}")
            result[video.stem] = dataset
    if not result:
        raise ValueError("В score/data/*/videos не найдены MP4")
    return result


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = arguments()
    log = configure_logging(args.log_file)
    log.info("Start | host=%s dataset=%s dry_run=%s include_not_completed=%s overwrite=%s", args.host, args.dataset, args.dry_run, args.include_not_completed, args.overwrite)
    token = args.token or os.environ.get("CVAT_ACCESS_TOKEN") or getpass.getpass("CVAT Personal Access Token: ")
    if not token:
        raise ValueError("Нужен CVAT Personal Access Token")
    datasets = ("fall", "adl") if args.dataset == "all" else (args.dataset,)
    targets = expected_clips(datasets)
    log.info("Expected clips | count=%d clips=%s", len(targets), ", ".join(sorted(targets)))
    client = CvatClient(args.host, token)

    tasks = client.list_all("/api/tasks")
    task_by_id = {task.get("id"): task for task in tasks}
    jobs = client.list_all("/api/jobs")
    log.info("CVAT inventory | tasks=%d jobs=%d", len(tasks), len(jobs))
    found: dict[str, dict[str, object]] = {}
    skipped_status: dict[str, str] = {}
    known_clips: set[str] = set()
    for job in jobs:
        task = task_by_id.get(job.get("task_id"))
        if not isinstance(task, dict):
            continue
        clip_id = task.get("name")
        if not isinstance(clip_id, str) or clip_id not in targets:
            continue
        known_clips.add(clip_id)
        if job.get("type", "annotation") != "annotation":
            log.info("Skip job | clip=%s job=%s reason=type:%s", clip_id, job.get("id"), job.get("type"))
            continue
        status = str(job.get("status", "unknown"))
        if not args.include_not_completed and status.lower() != "completed":
            skipped_status[clip_id] = status
            log.info("Skip job | clip=%s job=%s status=%s reason=not_completed", clip_id, job.get("id"), status)
            continue
        if clip_id in found:
            raise RuntimeError(
                f"Для {clip_id} найдено несколько annotation jobs. Один ролик должен быть одной задачей CVAT."
            )
        found[clip_id] = {"job": job, "task": task}

    deferred = sorted(set(targets) - set(found))
    missing = sorted(set(targets) - known_clips)
    for clip_id, record in sorted(found.items()):
        job = record["job"]
        log.info("Matched job | clip=%s task=%s job=%s status=%s", clip_id, record["task"]["id"], job["id"], job.get("status"))
    if deferred:
        log.info("Deferred | clips=%s", ", ".join(deferred))
    if missing:
        log.warning("No CVAT job at all | clips=%s", ", ".join(missing))
    if args.dry_run:
        log.info("Dry run complete | matched=%d deferred=%d missing=%d", len(found), len(deferred), len(missing))
        return 1 if missing else 0

    written = skipped_existing = 0
    for clip_id, record in sorted(found.items()):
        job, task = record["job"], record["task"]
        destination = DATA_ROOT / targets[clip_id] / "annotations"
        annotation_path = destination / f"{clip_id}.json"
        if annotation_path.exists() and not args.overwrite:
            skipped_existing += 1
            log.warning("Skip existing | clip=%s path=%s (pass --overwrite to replace)", clip_id, annotation_path)
            continue
        annotations = client.get(f"/api/jobs/{job['id']}/annotations")
        write_json(annotation_path, annotations)
        written += 1
        tags = len(annotations.get("tags", [])) if isinstance(annotations, dict) else -1
        tracks = len(annotations.get("tracks", [])) if isinstance(annotations, dict) else -1
        log.info("Written | clip=%s job=%s tracks=%s tags=%s destination=%s", clip_id, job["id"], tracks, tags, annotation_path.relative_to(ROOT))
    log.info("Complete | written=%d skipped_existing=%d skipped_not_completed=%d deferred=%d missing=%d log=%s", written, skipped_existing, len(skipped_status), len(deferred), len(missing), args.log_file)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
