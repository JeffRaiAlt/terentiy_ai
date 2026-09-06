from __future__ import annotations

from typing import Any

from terentiy.database.database import Database


class SQLiteMobileDeviceDao:
    """SQLite-доступ к активированным мобильным приложениям."""

    def __init__(self, database: Database) -> None:
        """Сохранить подключение SQLite для запросов к таблице mobile_devices."""
        self._database: Database = database

    def create(self, device_id: str, household_id: str, pin_hash: str, created_at: str) -> None:
        """Зарегистрировать приложение и сохранённый PBKDF2-хеш его PIN."""
        self._database.execute(
            "INSERT INTO mobile_devices (id, household_id, pin_hash, created_at) VALUES (?, ?, ?, ?)",
            (device_id, household_id, pin_hash, created_at),
        )

    def find(self, device_id: str) -> dict[str, Any] | None:
        """Найти приложение по постоянному идентификатору устройства."""
        return self._database.one("SELECT * FROM mobile_devices WHERE id = ?", (device_id,))
