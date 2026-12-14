"""Create durable pipeline jobs and lease state."""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "f08a3c2d1e7b"
down_revision: str | Sequence[str] | None = "e73b8e9672c1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("idempotency_key", sa.Text(), nullable=False, unique=True),
        sa.Column("request", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("worker_id", sa.Text()),
        sa.Column("generation", postgresql.UUID(as_uuid=True)),
        sa.Column("lease_token", postgresql.UUID(as_uuid=True)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("progress", postgresql.JSONB()),
        sa.Column("manifest", postgresql.JSONB()),
        sa.Column("error", postgresql.JSONB()),
        sa.Column(
            "abandoned_generations",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        schema="pipeline",
    )
    op.create_check_constraint(
        "ck_jobs_status", "jobs", "status IN ('queued', 'running', 'ready', 'failed')",
        schema="pipeline",
    )
    op.create_index(
        "ix_jobs_claimable", "jobs", ["status", "created_at"], schema="pipeline"
    )


def downgrade() -> None:
    op.drop_index("ix_jobs_claimable", table_name="jobs", schema="pipeline")
    op.drop_table("jobs", schema="pipeline")
