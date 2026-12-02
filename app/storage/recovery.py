from datetime import timedelta

from sqlalchemy import exists, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.storage.groups import claim_ready_group
from app.storage.models import IncomingMessage, MessageGroup, OrderMessage
from app.time_utils import utc_now


class RecoveryRepository:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        *,
        max_attempts: int,
        retry_delay_seconds: float,
    ):
        if max_attempts < 1:
            raise ValueError("Число попыток должно быть не меньше 1")

        if retry_delay_seconds < 0:
            raise ValueError("Пауза между попытками не может быть отрицательной")

        self.sessions = sessions
        self.max_attempts = max_attempts
        self.retry_delay = timedelta(seconds=retry_delay_seconds)

    async def restore_interrupted(self) -> dict:
        now = utc_now()

        retry_statement = (
            update(IncomingMessage)
            .where(
                IncomingMessage.status == "processing",
                IncomingMessage.attempts < self.max_attempts,
            )
            .values(
                status="received",
                processing_started_at=None,
                error_message="Предыдущий запуск завершился до окончания обработки",
                updated_at=now,
            )
            .returning(IncomingMessage.id)
        )

        exhausted_statement = (
            update(IncomingMessage)
            .where(
                IncomingMessage.status == "processing",
                IncomingMessage.attempts >= self.max_attempts,
            )
            .values(
                status="failed",
                processing_started_at=None,
                error_message="Обработка прервана. Лимит попыток исчерпан",
                updated_at=now,
            )
            .returning(IncomingMessage.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(retry_statement)
            returned_ids = list(result.scalars().all())

            result = await session.execute(exhausted_statement)
            exhausted_ids = list(result.scalars().all())

        return {"returned_to_queue": returned_ids, "attempts_exhausted": exhausted_ids}

    async def get_pending_messages(self, limit: int) -> list[dict]:
        if limit < 1:
            raise ValueError("Лимит должен быть не меньше 1")

        retry_before = utc_now() - self.retry_delay

        has_order = exists().where(OrderMessage.message_id == IncomingMessage.id)

        query = (
            select(IncomingMessage)
            .where(
                IncomingMessage.group_id.is_(None),
                IncomingMessage.attempts < self.max_attempts,
                ~has_order,
                or_(
                    IncomingMessage.status == "received",
                    (IncomingMessage.status == "failed")
                    & (IncomingMessage.updated_at <= retry_before),
                ),
            )
            .order_by(IncomingMessage.created_at, IncomingMessage.id)
            .limit(limit)
        )

        async with self.sessions() as session:
            result = await session.execute(query)

            return [
                {
                    "id": message.id,
                    "chat_id": message.chat_id,
                    "message_id": message.message_id,
                    "sender_id": message.sender_id,
                    "text": message.text,
                    "message_datetime": message.message_datetime,
                    "status": message.status,
                }
                for message in result.scalars()
            ]

    async def prepare_retry(self, internal_message_id: int) -> bool:
        retry_before = utc_now() - self.retry_delay

        has_order = exists().where(OrderMessage.message_id == IncomingMessage.id)

        statement = (
            update(IncomingMessage)
            .where(
                IncomingMessage.id == internal_message_id,
                IncomingMessage.group_id.is_(None),
                IncomingMessage.status == "failed",
                IncomingMessage.attempts < self.max_attempts,
                IncomingMessage.updated_at <= retry_before,
                ~has_order,
            )
            .values(status="received", processing_started_at=None, updated_at=utc_now())
            .returning(IncomingMessage.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(statement)
            return result.scalar_one_or_none() is not None

    async def claim_group(self) -> dict | None:
        async with self.sessions.begin() as session:
            return await claim_ready_group(session, now=utc_now())

    async def record_group_error(self, group_id: int, error_message: str) -> None:
        now = utc_now()

        async with self.sessions.begin() as session:
            result = await session.execute(
                select(IncomingMessage).where(IncomingMessage.group_id == group_id)
            )

            messages = result.scalars().all()

            if not messages or any(
                message.status != "processing" for message in messages
            ):
                raise ValueError(f"Группа {group_id} не находится в обработке")

            can_retry = all(
                message.attempts < self.max_attempts for message in messages
            )

            for message in messages:
                message.status = "received" if can_retry else "failed"
                message.processing_started_at = None
                message.error_message = error_message
                message.updated_at = now

            if can_retry:
                await session.execute(
                    update(MessageGroup)
                    .where(MessageGroup.id == group_id)
                    .values(ready_at=now + self.retry_delay)
                )
