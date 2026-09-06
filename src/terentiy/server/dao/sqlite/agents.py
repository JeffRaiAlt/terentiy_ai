from __future__ import annotations

from typing import Any

from terentiy.database.database import Database


class SQLiteAgentDao:
    """SQLite-доступ к агентам, привязанным к домовладениям."""

    def __init__(self, database: Database) -> None:
        """Сохранить подключение SQLite для запросов к таблице agents."""
        self._database: Database = database

    def create(self, values: tuple[str, ...]) -> None:
        """Создать агента с идентификатором, домовладением и метаданными камеры."""
        self._database.execute(
            "INSERT INTO agents (id, household_id, name, camera_id, software_version, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            values,
        )

    def list_for_household(self, household_id: str) -> list[dict[str, Any]]:
        """Вернуть агентов домовладения вместе с их последним heartbeat."""
        return self._database.all("""
            SELECT a.*, s.reported_at, s.agent_online, s.camera_connected,
                   s.stream_active, s.ml_ready, s.queue_size, s.last_frame_at
            FROM agents a LEFT JOIN device_status s ON s.agent_id = a.id
            WHERE a.household_id = ? ORDER BY a.created_at
        """, (household_id,))

    def belongs_to_household(self, agent_id: str, household_id: str) -> bool:
        """Проверить принадлежность агента указанному домовладению."""
        return self._database.one(
            "SELECT id FROM agents WHERE id = ? AND household_id = ?", (agent_id, household_id)
        ) is not None
