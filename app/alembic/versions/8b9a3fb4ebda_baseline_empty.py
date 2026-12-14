"""baseline_empty

Revision ID: 8b9a3fb4ebda
Revises:
Create Date: 2026-06-17 22:15:59.474067

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "8b9a3fb4ebda"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
