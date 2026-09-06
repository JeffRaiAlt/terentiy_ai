from __future__ import annotations

from terentiy.database.database import Database


class SQLiteHouseholdDao:
    """SQLite-доступ к реестру домовладений."""

    def __init__(self, database: Database) -> None:
        """Сохранить подключение SQLite для запросов к таблице households."""
        self._database: Database = database

    def ensure(self, household_id: str, name: str, created_at: str) -> None:
        """Создать домовладение, если код установки встретился впервые."""
        self._database.execute(
            "INSERT OR IGNORE INTO households (id, name, created_at) VALUES (?, ?, ?)",
            (household_id, name, created_at),
        )
