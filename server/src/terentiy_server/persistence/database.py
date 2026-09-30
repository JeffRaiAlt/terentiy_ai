"""Создание SQLAlchemy engine и короткоживущих сессий PostgreSQL."""

from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from terentiy_server.config.settings import DatabaseConfig


def create_database_engine(config: DatabaseConfig) -> Engine:
    """Создать общий pool соединений процесса.

    ``pool_pre_ping`` проверяет соединение перед выдачей из pool: после
    перезапуска PostgreSQL worker/API получают новое соединение, а не ошибку
    использования уже закрытого socket.
    """
    return create_engine(
        config.url,
        pool_pre_ping=True,
        pool_size=config.pool_size,
        max_overflow=config.max_overflow,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Вернуть фабрику независимых Session; транзакцией управляет вызывающий код."""
    return sessionmaker(bind=engine, expire_on_commit=False)


def check_database(session_factory: sessionmaker[Session]) -> bool:
    """Быстро проверить доступность БД для endpoint ``/health`` без записи данных."""
    try:
        with session_factory() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
