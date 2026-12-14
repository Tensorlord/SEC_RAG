"""Persist catalog metadata, selections, and foreground operations."""

from collections.abc import Sequence

from alembic import op

revision: str = "f4a5b6c7d8e9"
down_revision: str | Sequence[str] | None = "f08a3c2d1e7b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE pipeline.catalog_companies (
            cik text PRIMARY KEY, name text NOT NULL, refreshed double precision NOT NULL,
            revision text NOT NULL
        );
        CREATE TABLE pipeline.catalog_aliases (
            alias text PRIMARY KEY, cik text NOT NULL REFERENCES pipeline.catalog_companies(cik)
                ON DELETE CASCADE
        );
        CREATE TABLE pipeline.catalog_filings (
            accession text PRIMARY KEY, cik text NOT NULL REFERENCES pipeline.catalog_companies(cik)
                ON DELETE CASCADE, metadata jsonb NOT NULL
        );
        CREATE INDEX catalog_filings_cik_idx ON pipeline.catalog_filings(cik);
        CREATE TABLE pipeline.catalog_processing (
            accession text PRIMARY KEY, state text NOT NULL
        );
        CREATE TABLE pipeline.catalog_selections (
            id text PRIMARY KEY, cik text NOT NULL, revision text NOT NULL,
            created double precision NOT NULL, recency boolean NOT NULL,
            selectable boolean NOT NULL, bundles jsonb NOT NULL
        );
        CREATE TABLE pipeline.operations (
            operation_id text PRIMARY KEY, created_at double precision NOT NULL,
            deadline_at double precision NOT NULL, status text NOT NULL,
            paused_at double precision, completed_at double precision
        );
    """)


def downgrade() -> None:
    op.execute("""
        DROP TABLE pipeline.operations;
        DROP TABLE pipeline.catalog_selections;
        DROP TABLE pipeline.catalog_processing;
        DROP TABLE pipeline.catalog_filings;
        DROP TABLE pipeline.catalog_aliases;
        DROP TABLE pipeline.catalog_companies;
    """)
