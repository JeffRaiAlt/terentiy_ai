"""Initial PostgreSQL schema for the independent Terentiy server.

Revision ID: 0001_initial_server
Revises:
Create Date: 2026-09-21
"""

from migrations.sql_runner import run_revision_sql


revision = "0001_initial_server"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_revision_sql(revision, "upgrade")


def downgrade() -> None:
    run_revision_sql(revision, "downgrade")
