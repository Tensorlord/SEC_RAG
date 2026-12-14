"""Count how often a job is reclaimed after its worker lost the lease."""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "a7c1e9d2b3f4"
down_revision: str | Sequence[str] | None = "d4e5f6a1b2c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "jobs",
        sa.Column("reclaims", sa.Integer(), nullable=False, server_default=sa.text("0")),
        schema="pipeline",
    )


def downgrade() -> None:
    op.drop_column("jobs", "reclaims", schema="pipeline")
