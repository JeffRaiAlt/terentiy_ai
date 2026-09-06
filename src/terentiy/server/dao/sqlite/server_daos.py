"""Композиция SQLite DAO для сценариев backend-сервера."""

from __future__ import annotations

from typing import ContextManager

from terentiy.database.database import Database
from terentiy.server.dao.sqlite.agents import SQLiteAgentDao
from terentiy.server.dao.sqlite.device_status import SQLiteDeviceStatusDao
from terentiy.server.dao.sqlite.households import SQLiteHouseholdDao
from terentiy.server.dao.sqlite.mobiles import SQLiteMobileDeviceDao
from terentiy.server.dao.sqlite.tokens import SQLiteAccessTokenDao


class SQLiteServerDaos:
    """SQLite-композиция всех DAO и общей транзакции."""

    def __init__(self, database: Database) -> None:
        """Создать DAO одной SQLite-БД и сохранить их общую транзакцию."""
        self._database: Database = database  # Общее соединение и менеджер транзакций.
        self.households: SQLiteHouseholdDao = SQLiteHouseholdDao(database)  # Домовладения.
        self.mobiles: SQLiteMobileDeviceDao = SQLiteMobileDeviceDao(database)  # Мобильные приложения.
        self.tokens: SQLiteAccessTokenDao = SQLiteAccessTokenDao(database)  # Bearer-токены.
        self.agents: SQLiteAgentDao = SQLiteAgentDao(database)  # Edge-агенты.
        self.device_status: SQLiteDeviceStatusDao = SQLiteDeviceStatusDao(database)  # Heartbeat агентов.

    def transaction(self) -> ContextManager[None]:
        """Открыть SQLite-транзакцию, общую для нескольких DAO-операций."""
        return self._database.transaction()
