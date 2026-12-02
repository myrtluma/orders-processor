from datetime import datetime, timedelta

from sqlalchemy import exists, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.storage.models import IncomingMessage, MessageGroup


async def get_or_create_group(
    session: AsyncSession,
    *,
    chat_id: str,
    sender_id: str | None,
    received_at: datetime,
    wait: timedelta,
    continuation_wait: timedelta,
    max_wait: timedelta,
) -> MessageGroup:
    group = None

    if sender_id is not None:
        query = (
            select(MessageGroup)
            .where(
                MessageGroup.chat_id == chat_id,
                MessageGroup.sender_id == sender_id,
                MessageGroup.closed_at.is_(None),
                MessageGroup.ready_at > received_at,
            )
            .order_by(MessageGroup.ready_at.desc(), MessageGroup.id.desc())
            .limit(1)
        )

        result = await session.execute(query)
        group = result.scalar_one_or_none()

    if group is None:
        group = MessageGroup(
            chat_id=chat_id,
            sender_id=sender_id,
            ready_at=(
                received_at + min(wait, max_wait)
                if sender_id is not None
                else received_at
            ),
        )

        session.add(group)

    else:
        first_received_at = await session.scalar(
            select(func.min(IncomingMessage.created_at)).where(
                IncomingMessage.group_id == group.id
            )
        )
        if first_received_at is None:
            raise ValueError("В группе отсутствует первое сообщение")
        group.ready_at = min(
            received_at + continuation_wait, first_received_at + max_wait
        )

    await session.flush()
    return group


async def claim_ready_group(session: AsyncSession, *, now: datetime) -> dict | None:
    # Берем группу, когда все ее сообщения готовы к обработке.
    # Это условие подходит и для первой попытки, и после восстановления.
    belongs_to_group = IncomingMessage.group_id == MessageGroup.id

    has_messages = exists().where(belongs_to_group)

    has_unavailable_messages = exists().where(
        belongs_to_group, IncomingMessage.status != "received"
    )

    next_group_id = (
        select(MessageGroup.id)
        .where(MessageGroup.ready_at <= now, has_messages, ~has_unavailable_messages)
        .order_by(MessageGroup.ready_at, MessageGroup.id)
        .limit(1)
        .scalar_subquery()
    )

    # При первой попытке закрываем группу для новых сообщений.
    # При повторной попытке сохраняем исходное время закрытия.
    statement = (
        update(MessageGroup)
        .where(MessageGroup.id == next_group_id)
        .values(closed_at=func.coalesce(MessageGroup.closed_at, now))
        .returning(MessageGroup.id)
        .execution_options(synchronize_session=False)
    )

    result = await session.execute(statement)
    group_id = result.scalar_one_or_none()

    if group_id is None:
        return None

    query = (
        select(IncomingMessage)
        .where(IncomingMessage.group_id == group_id)
        .order_by(IncomingMessage.message_datetime, IncomingMessage.id)
    )

    result = await session.execute(query)
    messages = result.scalars().all()

    for message in messages:
        message.status = "processing"
        message.attempts += 1
        message.processing_started_at = now
        message.error_message = None
        message.updated_at = now

    await session.flush()

    return {
        "group_id": group_id,
        "messages": [
            {
                "id": message.id,
                "text": message.text,
                "message_datetime": message.message_datetime,
            }
            for message in messages
        ],
    }
