"""Include start_date in the facts key and retain distinct durations.

Revision ID: e73b8e9672c1
Revises: c3d4e5f6a1b2
Create Date: 2026-10-28
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e73b8e9672c1"
down_revision: str | Sequence[str] | None = "c3d4e5f6a1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_KEY = ("cik", "taxonomy", "concept", "unit", "start_date", "end_date", "accession")
_OLD_KEY = ("cik", "taxonomy", "concept", "unit", "end_date", "accession")


def upgrade() -> None:
    """Replace the old key with a NULLS NOT DISTINCT key including start_date."""
    op.drop_constraint("uq_facts_logical_key", "facts", type_="unique")

    # Clean up any historical duplicate rows before enforcing the wider key.
    op.execute(
        """
        DELETE FROM facts
        WHERE id IN (
            SELECT id
            FROM (
                SELECT id, ROW_NUMBER() OVER (
                    PARTITION BY cik, taxonomy, concept, unit, start_date, end_date, accession
                    ORDER BY id
                ) AS row_number
                FROM facts
            ) ranked
            WHERE row_number > 1
        )
        """
    )
    key_sql = ", ".join(_NEW_KEY)
    op.execute(
        f"ALTER TABLE facts ADD CONSTRAINT uq_facts_logical_key "
        f"UNIQUE NULLS NOT DISTINCT ({key_sql})"
    )


def downgrade() -> None:
    """Restore the old key only when no start-date-distinct rows would collide."""
    key_sql = ", ".join(_OLD_KEY)
    collisions = op.get_bind().execute(
        sa.text(
            f"SELECT 1 FROM facts GROUP BY {key_sql} HAVING COUNT(*) > 1 LIMIT 1"
        )
    ).first()
    if collisions:
        raise RuntimeError(
            "Cannot downgrade facts key: rows with different start_date values "
            "share the old logical key. Export or reconcile those rows first."
        )

    op.drop_constraint("uq_facts_logical_key", "facts", type_="unique")
    op.create_unique_constraint("uq_facts_logical_key", "facts", list(_OLD_KEY))
