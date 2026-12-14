"""create facts table

Revision ID: a1b2c3d4e5f6
Revises: 8b9a3fb4ebda
Create Date: 2026-06-20 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: str | Sequence[str] | None = "8b9a3fb4ebda"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the facts table for XBRL company facts."""
    op.create_table(
        "facts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("cik", sa.String(length=10), nullable=False),
        sa.Column("ticker", sa.String(length=20), nullable=False),
        sa.Column("taxonomy", sa.String(length=50), nullable=False),
        sa.Column("concept", sa.String(length=200), nullable=False),
        sa.Column("unit", sa.String(length=50), nullable=False),
        sa.Column("start_date", sa.String(length=10), nullable=True),
        sa.Column("end_date", sa.String(length=10), nullable=False),
        sa.Column("val", sa.Numeric(precision=30, scale=4), nullable=True),
        sa.Column("accession", sa.String(length=25), nullable=False),
        sa.Column("fiscal_year", sa.Integer(), nullable=True),
        sa.Column("fiscal_period", sa.String(length=10), nullable=True),
        sa.Column("form", sa.String(length=20), nullable=True),
        sa.Column("filed", sa.String(length=10), nullable=True),
        sa.Column("frame", sa.String(length=20), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_facts_cik", "facts", ["cik"])
    op.create_index("ix_facts_ticker", "facts", ["ticker"])
    op.create_index(
        "ix_facts_cik_concept_unit_end",
        "facts",
        ["cik", "concept", "unit", "end_date"],
    )


def downgrade() -> None:
    """Drop the facts table."""
    op.drop_index("ix_facts_cik_concept_unit_end", table_name="facts")
    op.drop_index("ix_facts_ticker", table_name="facts")
    op.drop_index("ix_facts_cik", table_name="facts")
    op.drop_table("facts")
