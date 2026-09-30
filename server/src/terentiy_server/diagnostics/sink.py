"""Append-only JSONL-диагностика ML для расследований и HTML-отчётов.

Это техническая телеметрия, а не источник прикладной истины: результат кадра
остаётся в PostgreSQL. JSONL хранит более подробную картину обработки и ссылку
на media asset, но никогда не дублирует байты JPEG.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


LOGGER = logging.getLogger(__name__)


class MlDiagnosticSink(Protocol):
    """Стабильная граница диагностики; worker не зависит от формата отчёта."""

    def append(self, event_type: str, payload: dict[str, Any]) -> None: ...


class NullMlDiagnosticSink:
    """Явный no-op для изолированного запуска analyzer без файловой записи."""

    def append(self, event_type: str, payload: dict[str, Any]) -> None:
        pass


@dataclass(frozen=True)
class JsonlMlDiagnosticSink:
    """Писать по одному самодостаточному UTF-8 JSON-объекту на событие.

    У каждого worker свой файл в каталоге даты. Это исключает конкурирующие
    записи нескольких процессов в один JSONL и позволяет отчёту читать все
    файлы рекурсивно.
    """

    root_directory: Path
    worker_id: str

    def append(self, event_type: str, payload: dict[str, Any]) -> None:
        """Добавить event с техническим временем записи и worker ID.

        ``recorded_at`` — момент обработки worker, поля payload могут содержать
        исходный ``captured_at`` камеры. Они различаются при накопившейся очереди.
        Ошибка диагностики только логируется: она не должна ретраить успешный ML.
        """
        recorded_at = datetime.now(timezone.utc)
        record = {
            "schema_version": 1,
            "event_type": event_type,
            "recorded_at": recorded_at.isoformat().replace("+00:00", "Z"),
            "worker_id": self.worker_id,
            **payload,
        }
        try:
            directory = self.root_directory / recorded_at.strftime("%Y-%m-%d")
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"worker-{self.worker_id}.jsonl"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str))
                stream.write("\n")
        except OSError:
            # Диагностика не должна остановить worker или превратить успешную
            # обработку в повторную задачу при временной проблеме диска.
            LOGGER.exception("ML diagnostic JSONL write failed | event_type=%s", event_type)
