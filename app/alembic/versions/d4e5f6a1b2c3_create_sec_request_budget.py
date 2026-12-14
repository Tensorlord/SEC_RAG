"""Persist SEC request grants and waiting priorities."""

from collections.abc import Sequence

from alembic import op

revision: str = "d4e5f6a1b2c3"
down_revision: str | Sequence[str] | None = "f4a5b6c7d8e9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE pipeline.sec_request_grants ("
        "id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, "
        "granted_at timestamptz NOT NULL, "
        "priority text NOT NULL CHECK (priority IN ('foreground', 'background'))"
        ")"
    )
    op.execute(
        "CREATE INDEX ix_sec_request_grants_granted_at "
        "ON pipeline.sec_request_grants (granted_at)"
    )
    op.execute(
        "CREATE TABLE pipeline.sec_request_waiters ("
        "id uuid PRIMARY KEY, "
        "priority text NOT NULL CHECK (priority IN ('foreground', 'background'))"
        ")"
    )


def downgrade() -> None:
    op.execute("DROP TABLE pipeline.sec_request_waiters")
    op.execute("DROP TABLE pipeline.sec_request_grants")
