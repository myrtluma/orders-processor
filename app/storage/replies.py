from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.storage.models import IncomingMessage, Manager, Order, OrderMessage
from app.time_utils import utc_now


class ReplyRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    async def get_pending_ids(self, chat_id: str, limit: int) -> list[int]:
        """Находит назначенные заказы, для которых пора отправить ответ."""
        query = (
            select(Order.id)
            .join(OrderMessage, OrderMessage.order_id == Order.id)
            .join(IncomingMessage, IncomingMessage.id == OrderMessage.message_id)
            .where(
                Order.manager_id.is_not(None),
                Order.reply_status == "pending",
                Order.reply_started_at.is_(None),
                OrderMessage.position == 1,
                IncomingMessage.chat_id == chat_id,
            )
            .order_by(Order.id)
            .limit(limit)
        )

        async with self.sessions() as session:
            result = await session.execute(query)
            return list(result.scalars())

    async def claim(self, order_id: int, chat_id: str) -> dict | None:
        """Резервирует отправку и находит первое сообщение заказа."""
        statement = (
            update(Order)
            .where(
                Order.id == order_id,
                Order.manager_id.is_not(None),
                Order.reply_status == "pending",
                Order.reply_started_at.is_(None),
            )
            .values(reply_started_at=utc_now())
            .returning(Order.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(statement)

            if result.scalar_one_or_none() is None:
                return None

            query = (
                select(
                    Manager.name.label("manager_name"),
                    IncomingMessage.chat_id,
                    IncomingMessage.message_id.label("source_mid"),
                )
                .select_from(Order)
                .join(Manager, Manager.id == Order.manager_id)
                .join(OrderMessage, OrderMessage.order_id == Order.id)
                .join(IncomingMessage, IncomingMessage.id == OrderMessage.message_id)
                .where(Order.id == order_id, OrderMessage.position == 1)
            )

            result = await session.execute(query)
            target = result.one_or_none()

            if target is None:
                raise ValueError(f"Для заказа №{order_id} нет первого сообщения")

            if target.chat_id != chat_id:
                raise ValueError(f"Заказ №{order_id} относится к другому чату")

            return {
                "order_id": order_id,
                "manager_name": target.manager_name,
                "chat_id": target.chat_id,
                "source_mid": target.source_mid,
            }

    async def mark_sent(self, order_id: int, reply_mid: str) -> None:
        """Сохраняет подтверждение MAX."""
        if not reply_mid:
            raise ValueError("MAX не вернул ID ответа")

        statement = (
            update(Order)
            .where(
                Order.id == order_id,
                Order.reply_status == "pending",
                Order.reply_started_at.is_not(None),
                Order.reply_mid.is_(None),
            )
            .values(reply_status="sent", reply_mid=reply_mid)
            .returning(Order.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(statement)

            if result.scalar_one_or_none() is None:
                raise ValueError(
                    f"Не удалось сохранить подтверждение для заказа №{order_id}"
                )
