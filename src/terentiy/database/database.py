from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ContextManager, Iterable, Iterator, Protocol


class Database(Protocol):
    """Интерфейс БД, от которого зависят DAO, но не конкретная СУБД."""

    def execute(self, sql: str, parameters: Iterable[Any] = ()) -> None: ...

    def one(self, sql: str, parameters: Iterable[Any] = ()) -> dict[str, Any] | None: ...

    def all(self, sql: str, parameters: Iterable[Any] = ()) -> list[dict[str, Any]]: ...

    def transaction(self) -> ContextManager[None]: ...

    def close(self) -> None: ...


class SQLiteDatabase:
    """Потокобезопасная SQLite-реализация интерфейса Database."""

    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            database_path, check_same_thread=False, isolation_level=None,
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.execute("PRAGMA journal_mode=WAL")
        self.execute("PRAGMA foreign_keys=ON")

    def execute(self, sql: str, parameters: Iterable[Any] = ()) -> None:
        """Выполнить изменяющий запрос; вне транзакции SQLite зафиксирует его сам."""
        with self._lock:
            self._connection.execute(sql, tuple(parameters))

    def one(self, sql: str, parameters: Iterable[Any] = ()) -> dict[str, Any] | None:
        """Вернуть одну строку как словарь либо None."""
        with self._lock:
            row = self._connection.execute(sql, tuple(parameters)).fetchone()
            return dict(row) if row else None

    def all(self, sql: str, parameters: Iterable[Any] = ()) -> list[dict[str, Any]]:
        """Вернуть все строки запроса как словари."""
        with self._lock:
            return [dict(row) for row in self._connection.execute(sql, tuple(parameters)).fetchall()]

    def execute_script(self, sql: str) -> None:
        """Выполнить SQL-скрипт; используется только универсальным проливщиком схемы."""
        with self._lock:
            self._connection.executescript(sql)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Открыть атомарную транзакцию, доступную нескольким DAO."""
        with self._lock:
            self._connection.execute("BEGIN")
            try:
                yield
            except Exception:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()

    def close(self) -> None:
        """Закрыть соединение с БД."""
        with self._lock:
            self._connection.close()
