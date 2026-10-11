"""Add critical zones, their alert rules, per-agent zone settings and zone events.

Revision ID: 0003_critical_zones
Revises: 0002_agent_ml_leases
Create Date: 2026-10-10
"""

from migrations.sql_runner import run_revision_sql


revision = "0003_critical_zones"
down_revision = "0002_agent_ml_leases"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_revision_sql(revision, "upgrade")


def downgrade() -> None:
    run_revision_sql(revision, "downgrade")
