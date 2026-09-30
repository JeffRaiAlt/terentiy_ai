"""Реестр installation code из отдельного локального секретного TOML-файла."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Installation:
    """Данные домохозяйства, которые разрешает конкретный код установки."""
    household_id: str
    household_name: str


class InstallationCodeRegistry:
    """Неизменяемое отображение кода активации в домохозяйство.

    Файл читается при композиции API, а не на каждом запросе: секреты не
    смешиваются с БД, а проверка активации остаётся обычным lookup в памяти.
    """
    def __init__(self, values: dict[str, Installation]) -> None:
        self._values = values

    @classmethod
    def from_file(cls, path: Path) -> "InstallationCodeRegistry":
        """Загрузить и провалидировать секретный список, запрещая пустые дубли."""
        with path.open("rb") as stream:
            rows = tomllib.load(stream).get("installation", [])
        values: dict[str, Installation] = {}
        for row in rows:
            code = str(row["code"])
            if not code or code in values:
                raise ValueError("Installation codes must be unique and non-empty")
            values[code] = Installation(str(row["id"]), str(row["name"]))
        return cls(values)

    def find(self, code: str) -> Installation | None:
        return self._values.get(code)
