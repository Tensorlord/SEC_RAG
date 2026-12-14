"""facts: dedup rows and add UNIQUE constraint on logical key

Revision ID: b2c3d4e5f6a1
Revises: a1b2c3d4e5f6
Create Date: 2026-06-20 00:00:00.000000

Two-step migration (order is critical):
  1. Delete duplicate rows, keeping the one with the lowest ``id`` per
     logical key ``(cik, taxonomy, concept, unit, end_date, accession)``.
  2. Add a UNIQUE constraint on those six columns so future inserts cannot
     re-introduce duplicates.

Adding the constraint before deduplication would fail with a
``UniqueViolation`` on the existing data.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a1"
down_revision: str | Sequence[str] | None = "a1b2c3d4e5f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Dedup facts rows then add UNIQUE constraint on logical key."""
    # Step 1: delete duplicate rows, keep the lowest-id row per logical key.
    # Uses a DELETE … USING subquery pattern that is safe under concurrent reads
    # because it runs inside the migration transaction.
    op.execute(
        """
        DELETE FROM facts
        WHERE id IN (
            SELECT id
            FROM (
                SELECT
                    id,
                    ROW_NUMBER() OVER (
                        PARTITION BY cik, taxonomy, concept, unit, end_date, accession
                        ORDER BY id
                    ) AS rn
                FROM facts
            ) ranked
            WHERE rn > 1
        )
        """
    )

    # Step 2: add the UNIQUE constraint (now safe — no duplicates remain).
    op.create_unique_constraint(
        "uq_facts_logical_key",
        "facts",
        ["cik", "taxonomy", "concept", "unit", "end_date", "accession"],
    )


def downgrade() -> None:
    """Remove the UNIQUE constraint (deleted duplicate rows are NOT restored)."""
    op.drop_constraint("uq_facts_logical_key", "facts", type_="unique")
