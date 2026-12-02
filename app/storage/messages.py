from datetime import datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.storage.groups import get_or_create_group
from app.storage.models import IncomingMessage, OrderMessage
from app.time_utils import to_database_datetime, utc_now


class MessageRepository:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        max_attempts: int,
        *,
        initial_wait_seconds: int = 60,
        continuation_wait_seconds: int = 30,
        max_wait_seconds: int = 180,
        classify=None,
    ):
        if max_attempts < 1:
            raise ValueError("Число попыток должно быть не меньше 1")

        self.classify = classify
        self.sessions = sessions
        self.max_attempts = max_attempts
        self.initial_wait = timedelta(seconds=initial_wait_seconds)
        self.continuation_wait = timedelta(seconds=continuation_wait_seconds)
        self.max_wait = timedelta(seconds=max_wait_seconds)
        if not (
            timedelta(0) < self.initial_wait <= self.max_wait
            and timedelta(0) < self.continuation_wait <= self.max_wait
        ):
            raise ValueError("Некорректные интервалы группировки")

    async def register(
        self,
        *,
        chat_id: str,
        message_id: str,
        text: str,
        message_datetime: datetime,
        sender_id: str | None,
        group_wait: timedelta | None = None,
        received_at: datetime | None = None,
    ) -> dict:
        if not isinstance(chat_id, str) or not chat_id.strip():
            raise ValueError("chat_id должен быть непустой строкой")

        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("message_id должен быть непустой строкой")

        if sender_id is not None and (
            not isinstance(sender_id, str) or not sender_id.strip()
        ):
            raise ValueError("sender_id должен быть непустой строкой")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст сообщения не должен быть пустым")

        if group_wait is not None and group_wait < timedelta(0):
            raise ValueError("Время ожидания группы не может быть отрицательным")

        if self.classify is not None and self.classify(text) != "free_form":
            group_wait = None

        message_datetime_utc = to_database_datetime(message_datetime)
        received_at = (
            to_database_datetime(received_at) if received_at is not None else utc_now()
        )

        async with self.sessions.begin() as session:
            statement = insert(IncomingMessage).values(
                chat_id=chat_id,
                message_id=message_id,
                sender_id=sender_id,
                text=text,
                message_datetime=message_datetime_utc,
                status="received",
                attempts=0,
                created_at=received_at,
                updated_at=received_at,
            )

            statement = statement.on_conflict_do_nothing(
                index_elements=["chat_id", "message_id"]
            ).returning(IncomingMessage.id)

            result = await session.execute(statement)
            inserted_id = result.scalar_one_or_none()

            if inserted_id is not None:
                group_id = None

                if group_wait is not None:
                    group = await get_or_create_group(
                        session,
                        chat_id=chat_id,
                        sender_id=sender_id,
                        received_at=received_at,
                        wait=group_wait,
                        continuation_wait=self.continuation_wait,
                        max_wait=self.max_wait,
                    )

                    group_id = group.id

                    await session.execute(
                        update(IncomingMessage)
                        .where(IncomingMessage.id == inserted_id)
                        .values(group_id=group_id)
                    )

                return {
                    "id": inserted_id,
                    "status": "received",
                    "group_id": group_id,
                    "is_new": True,
                }

            query = select(
                IncomingMessage.id, IncomingMessage.status, IncomingMessage.group_id
            ).where(
                IncomingMessage.chat_id == chat_id,
                IncomingMessage.message_id == message_id,
            )

            result = await session.execute(query)
            message = result.one()

            return {
                "id": message.id,
                "status": message.status,
                "group_id": message.group_id,
                "is_new": False,
            }

    async def claim(self, internal_message_id: int) -> bool:
        now = utc_now()

        statement = (
            update(IncomingMessage)
            .where(
                IncomingMessage.id == internal_message_id,
                IncomingMessage.group_id.is_(None),
                IncomingMessage.status == "received",
                IncomingMessage.attempts < self.max_attempts,
            )
            .values(
                status="processing",
                attempts=IncomingMessage.attempts + 1,
                processing_started_at=now,
                error_message=None,
                updated_at=now,
            )
            .returning(IncomingMessage.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(statement)
            return result.scalar_one_or_none() is not None

    async def get_state(self, internal_message_id: int) -> dict:
        async with self.sessions() as session:
            message = await session.get(IncomingMessage, internal_message_id)

            if message is None:
                raise ValueError(f"Сообщение с ID {internal_message_id} не найдено")

            query = (
                select(OrderMessage.order_id)
                .where(OrderMessage.message_id == internal_message_id)
                .order_by(OrderMessage.order_id)
            )

            result = await session.execute(query)
            order_ids = list(result.scalars())

            return {
                "message_id": message.id,
                "chat_id": message.chat_id,
                "source_message_id": message.message_id,
                "sender_id": message.sender_id,
                "group_id": message.group_id,
                "status": message.status,
                "text": message.text,
                "message_datetime": message.message_datetime,
                "attempts": message.attempts,
                "error_message": message.error_message,
                "order_ids": order_ids,
                "order_id": order_ids[0] if len(order_ids) == 1 else None,
            }

    async def mark_failed(self, internal_message_id: int, error_message: str) -> bool:
        statement = (
            update(IncomingMessage)
            .where(
                IncomingMessage.id == internal_message_id,
                IncomingMessage.status == "processing",
            )
            .values(
                status="failed",
                processing_started_at=None,
                error_message=error_message,
                updated_at=utc_now(),
            )
            .returning(IncomingMessage.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(statement)
            return result.scalar_one_or_none() is not None
