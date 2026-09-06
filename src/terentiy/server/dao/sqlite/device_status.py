from __future__ import annotations

from typing import Any

from terentiy.database.database import Database


class SQLiteDeviceStatusDao:
    """SQLite-доступ к последнему техническому статусу каждого агента."""

    def __init__(self, database: Database) -> None:
        """Сохранить подключение SQLite для запросов к таблице device_status."""
        self._database: Database = database

    def upsert(self, values: tuple[Any, ...]) -> None:
        """Вставить новый heartbeat или обновить ранее сохранённый heartbeat агента."""
        self._database.execute("""
            INSERT INTO device_status VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(agent_id) DO UPDATE SET
                reported_at=excluded.reported_at, agent_online=excluded.agent_online,
                camera_connected=excluded.camera_connected, stream_active=excluded.stream_active,
                ml_ready=excluded.ml_ready, queue_size=excluded.queue_size,
                software_version=excluded.software_version, model_version=excluded.model_version,
                last_frame_at=excluded.last_frame_at
        """, values)

    def find(self, agent_id: str) -> dict[str, Any] | None:
        """Вернуть последний статус агента либо None, если он не присылал heartbeat."""
        return self._database.one("SELECT ml_ready FROM device_status WHERE agent_id = ?", (agent_id,))
