"""Add zone switch, edit revision and alert rules.

Revision ID: 0004_zone_rules
Revises: 0003_critical_zones
Create Date: 2026-11-05
"""

from migrations.sql_runner import run_revision_sql


revision = "0004_zone_rules"
down_revision = "0003_critical_zones"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_revision_sql(revision, "upgrade")


def downgrade() -> None:
    run_revision_sql(revision, "downgrade")
