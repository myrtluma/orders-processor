from datetime import date, time

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.storage.models import IncomingMessage, MessageGroup, Order, OrderMessage
from app.time_utils import utc_now


class OrderRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    async def _create_order(
        self, session: AsyncSession, order_data: dict, source_ids: list[int]
    ) -> int:
        event_date = order_data["event_date"]
        event_time = order_data["event_time"]

        order = Order(
            source_message_id=source_ids[0],
            leads=order_data["leads"],
            event_type=order_data["event_type"],
            region=order_data["region"],
            city=order_data["city"],
            agent_name=order_data["agent_name"],
            celebrants=order_data["celebrants"],
            occasion_date=(
                date.fromisoformat(order_data["occasion_date"])
                if order_data["occasion_date"] is not None
                else None
            ),
            order_tags=order_data["order_tags"],
            event_date=(
                date.fromisoformat(event_date) if event_date is not None else None
            ),
            event_time=(
                time.fromisoformat(event_time) if event_time is not None else None
            ),
            agent_id=order_data["agent_id"],
            guest_count=order_data["guest_count"],
            comment=order_data["comment"],
        )

        session.add(order)
        await session.flush()

        for position, message_id in enumerate(source_ids, start=1):
            session.add(
                OrderMessage(
                    order_id=order.id, message_id=message_id, position=position
                )
            )

        return order.id

    @staticmethod
    def _has_phone(order_data: dict) -> bool:
        return any(
            isinstance(phone, str) and bool(phone.strip())
            for lead in order_data["leads"]
            for phone in lead["phones"]
        )

    async def _save_orders(
        self, session: AsyncSession, message_ids: list[int], orders_data: list[dict]
    ) -> dict:
        if not isinstance(orders_data, list):
            raise ValueError("Результат должен содержать список заказов")

        positions = {message_id: i for i, message_id in enumerate(message_ids)}
        saved = []
        skipped = []
        used_ids = set()
        recognized_ids = set()

        for order_data in orders_data:
            source_ids = order_data["source_message_ids"]
            if not isinstance(source_ids, list) or not source_ids:
                raise ValueError("У заказа должен быть список исходных сообщений")
            if any(type(message_id) is not int for message_id in source_ids):
                raise ValueError("ID исходного сообщения должен быть целым числом")
            selected = set(source_ids)
            if len(selected) != len(source_ids) or not selected <= positions.keys():
                raise ValueError("Некорректные ID исходных сообщений")

            ordered_sources = sorted(selected, key=positions.__getitem__)
            recognized_ids.update(selected)

            if not self._has_phone(order_data):
                skipped.append(
                    {
                        "source_message_ids": ordered_sources,
                        "reason": "missing_lead_phone",
                    }
                )
                continue

            order_id = await self._create_order(session, order_data, ordered_sources)
            used_ids.update(selected)
            saved.append({"order_id": order_id, "source_message_ids": ordered_sources})

        now = utc_now()
        if recognized_ids:
            await session.execute(
                update(IncomingMessage)
                .where(IncomingMessage.id.in_(recognized_ids))
                .values(status="processed", updated_at=now)
            )

        skipped_only_ids = recognized_ids - used_ids
        if skipped_only_ids:
            await session.execute(
                update(IncomingMessage)
                .where(IncomingMessage.id.in_(skipped_only_ids))
                .values(
                    error_message="Заявка не зарегистрирована: нет телефона заказчика"
                )
            )

        return {
            "status": "processed" if recognized_ids else "not_order",
            "orders": saved,
            "order_ids": [order["order_id"] for order in saved],
            "order_id": saved[0]["order_id"] if len(saved) == 1 else None,
            "source_message_ids": [i for i in message_ids if i in used_ids],
            "skipped_orders": skipped,
        }

    async def save_result(
        self, internal_message_id: int, orders_data: list[dict]
    ) -> dict:
        statement = (
            update(IncomingMessage)
            .where(
                IncomingMessage.id == internal_message_id,
                IncomingMessage.group_id.is_(None),
                IncomingMessage.status == "processing",
            )
            .values(
                status="not_order",
                processing_started_at=None,
                error_message=None,
                updated_at=utc_now(),
            )
            .returning(IncomingMessage.id)
        )

        async with self.sessions.begin() as session:
            result = await session.execute(statement)
            if result.scalar_one_or_none() is None:
                raise ValueError("Сообщение не находится в обработке")
            saved = await self._save_orders(session, [internal_message_id], orders_data)

        return {"message_id": internal_message_id, **saved}

    async def save_group_result(self, group_id: int, orders_data: list[dict]) -> dict:
        async with self.sessions.begin() as session:
            closed_groups = select(MessageGroup.id).where(
                MessageGroup.id == group_id, MessageGroup.closed_at.is_not(None)
            )

            statement = (
                update(IncomingMessage)
                .where(
                    IncomingMessage.group_id.in_(closed_groups),
                    IncomingMessage.status == "processing",
                )
                .values(
                    status="not_order",
                    processing_started_at=None,
                    error_message=None,
                    updated_at=utc_now(),
                )
                .returning(IncomingMessage.id)
            )

            result = await session.execute(statement)
            processing_ids = set(result.scalars())
            if not processing_ids:
                raise ValueError(f"Группа {group_id} не находится в обработке")

            result = await session.execute(
                select(IncomingMessage.id)
                .where(IncomingMessage.group_id == group_id)
                .order_by(IncomingMessage.message_datetime, IncomingMessage.id)
            )
            message_ids = list(result.scalars())
            if processing_ids != set(message_ids):
                raise ValueError(
                    f"Не все сообщения группы {group_id} находятся в обработке"
                )

            saved = await self._save_orders(session, message_ids, orders_data)

        return {"group_id": group_id, **saved}

    async def get(self, order_id: int) -> dict:
        async with self.sessions() as session:
            order = await session.get(Order, order_id)

            if order is None:
                raise ValueError(f"Заказ №{order_id} не найден")

            query = (
                select(OrderMessage.message_id)
                .where(OrderMessage.order_id == order_id)
                .order_by(OrderMessage.position)
            )

            result = await session.execute(query)
            source_ids = list(result.scalars())

            return {
                "order_id": order.id,
                "source_message_id": order.source_message_id,
                "source_message_ids": source_ids,
                "leads": order.leads,
                "event_type": order.event_type,
                "region": order.region,
                "city": order.city,
                "agent_name": order.agent_name,
                "celebrants": order.celebrants,
                "occasion_date": (
                    order.occasion_date.isoformat()
                    if order.occasion_date is not None
                    else None
                ),
                "order_tags": order.order_tags,
                "event_date": (
                    order.event_date.isoformat()
                    if order.event_date is not None
                    else None
                ),
                "event_time": (
                    order.event_time.isoformat(timespec="minutes")
                    if order.event_time is not None
                    else None
                ),
                "agent_id": order.agent_id,
                "guest_count": order.guest_count,
                "comment": order.comment,
                "manager_id": order.manager_id,
                "assignment_date": (
                    order.assignment_date.isoformat()
                    if order.assignment_date is not None
                    else None
                ),
                "assigned_at": (
                    order.assigned_at.isoformat()
                    if order.assigned_at is not None
                    else None
                ),
                "reply_status": order.reply_status,
            }

    async def get_unassigned_ids(self, limit: int) -> list[int]:
        if limit < 1:
            raise ValueError("Лимит должен быть не меньше 1")

        query = (
            select(Order.id)
            .where(Order.manager_id.is_(None))
            .order_by(Order.created_at, Order.id)
            .limit(limit)
        )

        async with self.sessions() as session:
            result = await session.execute(query)
            return list(result.scalars())
