from datetime import date, datetime, time

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    Time,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.storage.base import Base
from app.time_utils import utc_now


class MessageGroup(Base):
    __tablename__ = "message_groups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chat_id: Mapped[str] = mapped_column(String, nullable=False)
    sender_id: Mapped[str | None] = mapped_column(String, nullable=True)
    ready_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class IncomingMessage(Base):
    __tablename__ = "messages"

    __table_args__ = (
        UniqueConstraint("chat_id", "message_id", name="uq_messages_chat_message"),
        CheckConstraint(
            "status IN "
            "('received', 'processing', 'processed', 'not_order', 'failed')",
            name="ck_messages_status",
        ),
        CheckConstraint("attempts >= 0", name="ck_messages_attempts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chat_id: Mapped[str] = mapped_column(String, nullable=False)
    message_id: Mapped[str] = mapped_column(String, nullable=False)
    sender_id: Mapped[str | None] = mapped_column(String, nullable=True)

    group_id: Mapped[int | None] = mapped_column(
        ForeignKey("message_groups.id", name="fk_messages_group"),
        nullable=True,
        index=True,
    )

    text: Mapped[str] = mapped_column(Text, nullable=False)
    message_datetime: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    status: Mapped[str] = mapped_column(
        String,
        nullable=False,
        default="received",
        server_default="received",
        index=True,
    )

    attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now, onupdate=utc_now
    )


class Manager(Base):
    __tablename__ = "managers"

    __table_args__ = (
        UniqueConstraint("queue_position", name="uq_managers_queue_position"),
        CheckConstraint("queue_position > 0", name="ck_managers_queue_position"),
        CheckConstraint("is_active IN (0, 1)", name="ck_managers_is_active"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    queue_position: Mapped[int] = mapped_column(Integer, nullable=False)

    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="1"
    )


class ManagerShift(Base):
    __tablename__ = "manager_shifts"

    __table_args__ = (
        UniqueConstraint(
            "manager_id", "work_date", name="uq_manager_shifts_manager_date"
        ),
        CheckConstraint("start_time < end_time", name="ck_manager_shifts_time"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    manager_id: Mapped[int] = mapped_column(
        ForeignKey("managers.id", name="fk_manager_shifts_manager"), nullable=False
    )

    work_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)

    start_time: Mapped[time] = mapped_column(Time, nullable=False)
    end_time: Mapped[time] = mapped_column(Time, nullable=False)


class Order(Base):
    __tablename__ = "orders"

    __table_args__ = (
        CheckConstraint(
            "guest_count IS NULL OR guest_count > 0", name="ck_orders_guest_count"
        ),
        CheckConstraint(
            "reply_status IN ('pending', 'sent', 'failed')",
            name="ck_orders_reply_status",
        ),
        CheckConstraint(
            "(manager_id IS NULL AND assignment_date IS NULL "
            "AND assigned_at IS NULL) OR "
            "(manager_id IS NOT NULL AND assignment_date IS NOT NULL "
            "AND assigned_at IS NOT NULL)",
            name="ck_orders_assignment",
        ),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    source_message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", name="fk_orders_source_message"), nullable=False
    )

    leads: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    event_type: Mapped[str | None] = mapped_column(String, nullable=True)
    region: Mapped[str | None] = mapped_column(String, nullable=True)
    city: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_name: Mapped[str | None] = mapped_column(String, nullable=True)
    celebrants: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    occasion_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    order_tags: Mapped[list[str]] = mapped_column(JSON, nullable=False)

    event_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    event_time: Mapped[time | None] = mapped_column(Time, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    guest_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)

    manager_id: Mapped[int | None] = mapped_column(
        ForeignKey("managers.id", name="fk_orders_manager"), nullable=True, index=True
    )

    assignment_date: Mapped[date | None] = mapped_column(
        Date, nullable=True, index=True
    )

    assigned_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    reply_status: Mapped[str] = mapped_column(
        String, nullable=False, default="pending", server_default="pending", index=True
    )

    reply_started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    reply_mid: Mapped[str | None] = mapped_column(String, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )


class AssignmentQueue(Base):
    __tablename__ = "assignment_queue"

    work_date: Mapped[date] = mapped_column(Date, primary_key=True)

    last_manager_id: Mapped[int | None] = mapped_column(
        ForeignKey("managers.id", name="fk_assignment_queue_manager"), nullable=True
    )


class OrderMessage(Base):
    __tablename__ = "order_messages"

    __table_args__ = (
        UniqueConstraint("order_id", "position", name="uq_order_messages_position"),
        CheckConstraint("position >= 1", name="ck_order_messages_position"),
    )

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.id", name="fk_order_messages_order"), primary_key=True
    )

    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", name="fk_order_messages_message"), primary_key=True
    )

    position: Mapped[int] = mapped_column(Integer, nullable=False)
