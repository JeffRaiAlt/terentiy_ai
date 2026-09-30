"""Явная точка миграции: API и worker никогда не меняют схему сами."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine

from terentiy_server.config.settings import ServerSettings, config_path_from_environment


def _current_revisions(database_url: str) -> tuple[str, ...]:
    """Прочитать применённые Alembic revision без изменения БД."""
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            return tuple(MigrationContext.configure(connection).get_current_heads())
    finally:
        engine.dispose()


def _format_revisions(revisions: tuple[str, ...]) -> str:
    return ", ".join(revisions) if revisions else "(none)"


def upgrade(config_path: str | Path) -> None:
    """Довести PostgreSQL до Alembic ``head`` и проверить фактический результат.

    Цепочка: находим config и deployment root -> строим Alembic Config ->
    сравниваем текущие/целевые revision -> запускаем upgrade только при отличии
    -> повторно читаем revision. Последняя проверка не даёт команде сообщить об
    успехе, если Alembic завершился, но схема осталась в неожиданном состоянии.
    """
    resolved_config_path = Path(config_path).resolve()
    os.environ["TERENTIY_SERVER_CONFIG"] = str(resolved_config_path)
    settings = ServerSettings.from_file(resolved_config_path)
    # Установленный wheel лежит в site-packages, а migrations — рядом с config
    # deployment (/app). Сначала ищем deployment root, затем fallback для
    # editable локальной разработки из исходного дерева.
    candidates = (Path.cwd(), resolved_config_path.parent.parent, Path(__file__).resolve().parents[2])
    project_root = next((candidate for candidate in candidates if (candidate / "alembic.ini").is_file()), None)
    if project_root is None:
        raise RuntimeError("Unable to locate alembic.ini beside the server deployment")
    project_root_string = str(project_root)
    if project_root_string not in sys.path:
        sys.path.insert(0, project_root_string)
    alembic_config = Config(str(project_root / "alembic.ini"))
    alembic_config.set_main_option("script_location", str(project_root / "migrations"))
    # Возможны несколько heads, поэтому сравниваем кортеж, а не один revision.
    target_revisions = tuple(ScriptDirectory.from_config(alembic_config).get_heads())
    current_revisions = _current_revisions(settings.database.url)
    if current_revisions == target_revisions:
        print(f"Database schema is already up to date: {_format_revisions(current_revisions)}")
        return

    print(
        "Applying database migrations: "
        f"{_format_revisions(current_revisions)} -> {_format_revisions(target_revisions)}"
    )
    command.upgrade(alembic_config, "head")
    applied_revisions = _current_revisions(settings.database.url)
    if applied_revisions != target_revisions:
        raise RuntimeError(
            "Migration command finished, but the database revision is unexpected: "
            f"expected {_format_revisions(target_revisions)}, "
            f"got {_format_revisions(applied_revisions)}"
        )
    print(f"Database schema is up to date: {_format_revisions(applied_revisions)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Terentiy PostgreSQL migrations")
    parser.add_argument("--config", type=Path, default=config_path_from_environment())
    arguments = parser.parse_args()
    upgrade(arguments.config)


if __name__ == "__main__":
    main()
