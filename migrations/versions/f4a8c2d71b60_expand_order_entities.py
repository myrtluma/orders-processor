"""Expand order entities and allow multiple orders per message."""

import json

from alembic import op
import sqlalchemy as sa


revision = "f4a8c2d71b60"
down_revision = "9b3ebfb0a97b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    connection = op.get_bind()
    old_sequence = connection.execute(
        sa.text("SELECT seq FROM sqlite_sequence WHERE name = 'orders'")
    )
    old_sequence = old_sequence.scalar_one_or_none() or 0

    op.add_column("orders", sa.Column("leads", sa.JSON(), nullable=True))
    op.add_column("orders", sa.Column("event_type", sa.String(), nullable=True))
    op.add_column("orders", sa.Column("city", sa.String(), nullable=True))
    op.add_column("orders", sa.Column("agent_name", sa.String(), nullable=True))
    op.add_column("orders", sa.Column("celebrants", sa.JSON(), nullable=True))
    op.add_column("orders", sa.Column("occasion_date", sa.Date(), nullable=True))
    op.add_column("orders", sa.Column("order_tags", sa.JSON(), nullable=True))

    rows = (
        connection.execute(sa.text("SELECT id, lead_name, lead_phones FROM orders"))
        .mappings()
        .all()
    )

    for row in rows:
        phones = json.loads(row["lead_phones"]) if row["lead_phones"] else []
        phones = phones or []
        leads = (
            [{"name": row["lead_name"], "phones": phones}]
            if row["lead_name"] or phones
            else []
        )
        connection.execute(
            sa.text(
                "UPDATE orders SET leads = :leads, celebrants = '[]', "
                "order_tags = '[]' WHERE id = :id"
            ),
            {"id": row["id"], "leads": json.dumps(leads, ensure_ascii=False)},
        )

    op.execute(
        "CREATE TEMP TABLE order_messages_backup AS SELECT * FROM order_messages"
    )
    op.drop_table("order_messages")

    with op.batch_alter_table(
        "orders", recreate="always", table_kwargs={"sqlite_autoincrement": True}
    ) as batch:
        batch.drop_constraint("uq_orders_source_message", type_="unique")
        batch.drop_column("lead_name")
        batch.drop_column("lead_phones")
        batch.alter_column("leads", existing_type=sa.JSON(), nullable=False)
        batch.alter_column("celebrants", existing_type=sa.JSON(), nullable=False)
        batch.alter_column("order_tags", existing_type=sa.JSON(), nullable=False)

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

    op.execute("INSERT INTO order_messages SELECT * FROM order_messages_backup")
    op.execute("DROP TABLE order_messages_backup")
    connection.execute(
        sa.text(
            "UPDATE sqlite_sequence SET seq = MAX(seq, :old_seq) WHERE name = 'orders'"
        ),
        {"old_seq": old_sequence},
    )
    connection.execute(
        sa.text(
            "INSERT INTO sqlite_sequence (name, seq) SELECT 'orders', :old_seq "
            "WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = 'orders')"
        ),
        {"old_seq": old_sequence},
    )

    if connection.exec_driver_sql("PRAGMA foreign_key_check").fetchone():
        raise RuntimeError("Нарушена целостность связей базы данных")


def downgrade() -> None:
    raise RuntimeError(
        "Обратная миграция может потерять данные. Используй резервную копию БД."
    )
