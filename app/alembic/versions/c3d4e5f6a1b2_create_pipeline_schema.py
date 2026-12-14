"""Create the schema owned by the new pipeline persistence layer."""

from collections.abc import Sequence

from alembic import op

revision: str = "c3d4e5f6a1b2"
down_revision: str | Sequence[str] | None = "b2c3d4e5f6a1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA pipeline")


def downgrade() -> None:
    op.execute("DROP SCHEMA pipeline")
