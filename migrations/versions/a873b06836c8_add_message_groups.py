"""add message groups

Revision ID: a873b06836c8
Revises: e32bef255b55
"""

from alembic import op
import sqlalchemy as sa


revision = "a873b06836c8"
down_revision = "e32bef255b55"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "message_groups",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("chat_id", sa.String(), nullable=False),
        sa.Column("sender_id", sa.String(), nullable=True),
        sa.Column("ready_at", sa.DateTime(), nullable=False),
        sa.Column("closed_at", sa.DateTime(), nullable=True),
    )

    op.create_index("ix_message_groups_ready_at", "message_groups", ["ready_at"])

    op.execute(
        "ALTER TABLE messages ADD COLUMN group_id INTEGER "
        "CONSTRAINT fk_messages_group REFERENCES message_groups(id)"
    )

    op.create_index("ix_messages_group_id", "messages", ["group_id"])


def downgrade() -> None:
    op.drop_index("ix_messages_group_id", table_name="messages")
    op.execute("ALTER TABLE messages DROP COLUMN group_id")
    op.drop_index("ix_message_groups_ready_at", table_name="message_groups")
    op.drop_table("message_groups")
