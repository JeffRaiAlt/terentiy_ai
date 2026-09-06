"""Реестр заранее выданных кодов установок, читаемый из отдельного TOML-файла."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Installation:
    """Домовладение, которому соответствует один общий код установки."""

    household_id: str
    household_name: str


class InstallationCodeRegistry:
    """Внешний источник кодов, не сохраняемых в рабочей БД."""

    def __init__(self, codes: dict[str, Installation]) -> None:
        self._codes = codes

    @classmethod
    def load_installation_code_from_file(cls, path: str | Path) -> "InstallationCodeRegistry":
        """Загрузить список установок из TOML-конфигурации."""
        with Path(path).open("rb") as file:
            rows = tomllib.load(file).get("installation", [])
        codes: dict[str, Installation] = {}
        for row in rows:
            code = str(row["code"])
            if code in codes:
                raise ValueError(f"Duplicate installation code: {code}")
            codes[code] = Installation(str(row["id"]), str(row["name"]))
        return cls(codes)

    def find(self, code: str) -> Installation | None:
        """Вернуть установку по коду либо None, если код неизвестен."""
        return self._codes.get(code)
