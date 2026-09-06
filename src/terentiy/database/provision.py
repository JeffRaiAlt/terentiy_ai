"""Универсальная проливка версионируемых SQL-скриптов в локальную БД."""

from __future__ import annotations

import hashlib
import argparse
from importlib.resources import files
from pathlib import Path

from terentiy.database.database import SQLiteDatabase


def provision_database(database_path: Path) -> None:
    """Применить каждый новый SQL-скрипт из общего каталога ровно один раз."""
    database = SQLiteDatabase(database_path)
    try:
        database.execute_script("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                name TEXT PRIMARY KEY,
                checksum TEXT NOT NULL,
                applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        scripts = sorted(
            script for script in files("terentiy.database").joinpath("sql", "sqlite").iterdir()
            if script.name.endswith(".sql")
        )
        for script in scripts:
            content = script.read_text(encoding="utf-8")
            checksum = hashlib.sha256(content.encode("utf-8")).hexdigest()
            applied = database.one(
                "SELECT checksum FROM schema_migrations WHERE name = ?", (script.name,),
            )
            if applied is None:
                database.execute_script(content)
                database.execute(
                    "INSERT INTO schema_migrations (name, checksum) VALUES (?, ?)",
                    (script.name, checksum),
                )
            elif applied["checksum"] != checksum:
                raise RuntimeError(f"Applied migration was changed: {script.name}")
    finally:
        database.close()


def main() -> None:
    """Пролить SQL-скрипты в БД, путь к которой указан в аргументе CLI."""
    parser = argparse.ArgumentParser(description="Apply Terentiy database migrations")
    parser.add_argument("--database", required=True, type=Path)
    args = parser.parse_args()
    provision_database(args.database)


if __name__ == "__main__":
    main()
