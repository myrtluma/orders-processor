"""Separate region and city in orders without inferring historical cities."""

from alembic import op
import sqlalchemy as sa

revision = "71e4b829ac06"
down_revision = "f4a8c2d71b60"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("orders", sa.Column("region", sa.String(), nullable=True))
    op.execute(sa.text("UPDATE orders SET region = city, city = NULL"))


def downgrade() -> None:
    # Refuse to silently destroy newly collected city data.
    connection = op.get_bind()
    count = connection.execute(
        sa.text("SELECT COUNT(*) FROM orders WHERE city IS NOT NULL")
    ).scalar_one()
    if count:
        raise RuntimeError(
            "Откат приведет к потере городов. Сначала сохраните данные city."
        )
    op.execute(sa.text("UPDATE orders SET city = region"))
    op.drop_column("orders", "region")
