"""add order messages

Revision ID: 126934ec3ad9
Revises: a873b06836c8
Create Date: 2026-11-21 19:59:31.271700
"""

from alembic import op
import sqlalchemy as sa


revision = "126934ec3ad9"
down_revision = "a873b06836c8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "order_messages",
        sa.Column("order_id", sa.Integer(), nullable=False),
        sa.Column("message_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.CheckConstraint("position >= 1", name="ck_order_messages_position"),
        sa.ForeignKeyConstraint(
            ["message_id"], ["messages.id"], name="fk_order_messages_message"
        ),
        sa.ForeignKeyConstraint(
            ["order_id"], ["orders.id"], name="fk_order_messages_order"
        ),
        sa.PrimaryKeyConstraint("order_id", "message_id"),
        sa.UniqueConstraint("order_id", "position", name="uq_order_messages_position"),
    )

    op.execute(
        "INSERT INTO order_messages (order_id, message_id, position) "
        "SELECT id, source_message_id, 1 FROM orders"
    )


def downgrade() -> None:
    op.drop_table("order_messages")
