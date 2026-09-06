"""Независимые от СУБД контракты DAO сценария установки."""

from __future__ import annotations

from typing import Any, ContextManager, Protocol


class HouseholdDao(Protocol):
    """Доступ к домовладениям."""

    def ensure(self, household_id: str, name: str, created_at: str) -> None:
        """Создать домовладение, если оно еще не существует."""


class MobileDeviceDao(Protocol):
    """Доступ к зарегистрированным мобильным приложениям."""

    def create(self, device_id: str, household_id: str, pin_hash: str, created_at: str) -> None:
        """Зарегистрировать приложение с индивидуальным PIN."""

    def find(self, device_id: str) -> dict[str, Any] | None:
        """Найти приложение по его постоянному локальному идентификатору."""


class AccessTokenDao(Protocol):
    """Доступ к bearer-токенам мобильных приложений и агентов."""

    def create(self, token_hash: str, principal_type: str, principal_id: str, created_at: str) -> None:
        """Сохранить хеш токена и его владельца."""

    def find_principal(self, token_hash: str, principal_type: str) -> dict[str, Any] | None:
        """Найти владельца токена ожидаемого типа либо вернуть None."""


class AgentDao(Protocol):
    """Доступ к агентам, привязанным к домовладениям."""

    def create(self, values: tuple[str, ...]) -> None:
        """Создать агента, принадлежащего домовладению."""

    def list_for_household(self, household_id: str) -> list[dict[str, Any]]:
        """Вернуть агентов домовладения и их последний статус."""

    def belongs_to_household(self, agent_id: str, household_id: str) -> bool:
        """Проверить принадлежность агента домовладению."""


class DeviceStatusDao(Protocol):
    """Доступ к последнему heartbeat каждого агента."""

    def upsert(self, values: tuple[Any, ...]) -> None:
        """Создать или заменить последний статус агента."""

    def find(self, agent_id: str) -> dict[str, Any] | None:
        """Вернуть последний статус агента либо None."""


class ServerDaos(Protocol):
    """Набор DAO одной реализации SQL-диалекта и её единица работы."""

    households: HouseholdDao
    mobiles: MobileDeviceDao
    tokens: AccessTokenDao
    agents: AgentDao
    device_status: DeviceStatusDao

    def transaction(self) -> ContextManager[None]:
        """Открыть транзакцию, общую для нескольких вызовов DAO."""
