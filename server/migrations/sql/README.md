# Versioned migration SQL

Alembic owns the revision graph and records applied revisions in
`alembic_version`. The database changes themselves live here as reviewable SQL.

Each Alembic revision `<revision>` has its own directory:

```text
migrations/
  versions/<revision>_description.py
  sql/<revision>/
    upgrade.sql
    downgrade.sql
```

Run scripts only through Alembic (`terentiy-server-migrate`), never with `psql`
directly. The Alembic revision supplies the correct ordering, transactional
context and revision bookkeeping. SQL scripts must be UTF-8, PostgreSQL-specific
and static: do not interpolate runtime values into them.
