from __future__ import annotations

from terentiy.database.database import Database


class SQLiteAccessTokenDao:
    """SQLite-доступ к bearer-токенам мобильных приложений и агентов."""

    def __init__(self, database: Database) -> None:
        """Сохранить подключение SQLite для запросов к таблице access_tokens."""
        self._database: Database = database

    def create(self, token_hash: str, principal_type: str, principal_id: str, created_at: str) -> None:
        """Сохранить хеш токена и тип с идентификатором его владельца."""
        self._database.execute(
            "INSERT INTO access_tokens (token_hash, principal_type, principal_id, created_at) VALUES (?, ?, ?, ?)",
            (token_hash, principal_type, principal_id, created_at),
        )

    def find_principal(self, token_hash: str, principal_type: str) -> dict[str, object] | None:
        """Найти владельца токена нужного типа либо вернуть None."""
        return self._database.one(
            "SELECT principal_id FROM access_tokens WHERE token_hash = ? AND principal_type = ?",
            (token_hash, principal_type),
        )

    def delete_for_principal(self, principal_type: str, principal_id: str) -> None:
        """Удалить токены конкретного владельца и заданного типа."""
        self._database.execute(
            "DELETE FROM access_tokens WHERE principal_type = ? AND principal_id = ?",
            (principal_type, principal_id),
        )
