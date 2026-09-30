"""Add durable, expiring ownership of each agent ML stream.

Revision ID: 0002_agent_ml_leases
Revises: 0001_initial_server
Create Date: 2026-09-23
"""

from migrations.sql_runner import run_revision_sql


revision = "0002_agent_ml_leases"
down_revision = "0001_initial_server"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_revision_sql(revision, "upgrade")


def downgrade() -> None:
    run_revision_sql(revision, "downgrade")
