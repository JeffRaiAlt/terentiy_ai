"""Run versioned PostgreSQL scripts while Alembic manages revision state."""

from __future__ import annotations

from pathlib import Path

from alembic import context, op


SQL_ROOT = Path(__file__).resolve().parent / "sql"


def run_revision_sql(revision: str, direction: str) -> None:
    """Execute ``upgrade.sql`` or ``downgrade.sql`` for an Alembic revision.

    The files are repository-controlled static SQL, so no values are interpolated
    into them. Alembic remains responsible for transactions and revision history.
    """
    script_path = SQL_ROOT / revision / f"{direction}.sql"
    try:
        sql = script_path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise RuntimeError(f"SQL script for Alembic revision is missing: {script_path}") from error
    if not sql.strip():
        raise RuntimeError(f"SQL script for Alembic revision is empty: {script_path}")

    if context.is_offline_mode():
        op.execute(sql)
    else:
        op.get_bind().exec_driver_sql(sql)
