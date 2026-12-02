from collections.abc import Callable
from datetime import date, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.assignment.rules import AssignmentDecision, ManagerShiftData
from app.storage.models import AssignmentQueue, Manager, ManagerShift, Order
from app.time_utils import to_database_datetime, to_moscow_datetime


SelectionRule = Callable[
    [list[ManagerShiftData], dict[date, int], datetime], AssignmentDecision
]


class AssignmentRepository:
    def __init__(
        self, sessions: async_sessionmaker[AsyncSession], selection_rule: SelectionRule
    ):
        self.sessions = sessions
        self.selection_rule = selection_rule

    async def assign(self, order_id: int, assignment_datetime: datetime) -> dict:
        local_datetime = to_moscow_datetime(assignment_datetime)
        today = local_datetime.date()
        tomorrow = today + timedelta(days=1)

        assigned_at_utc = to_database_datetime(assignment_datetime)

        async with self.sessions.begin() as session:
            lock_statement = (
                update(Order)
                .where(Order.id == order_id, Order.manager_id.is_(None))
                .values(manager_id=None)
                .returning(Order.id)
            )

            result = await session.execute(lock_statement)
            result.scalar_one_or_none()

            order = await session.get(Order, order_id)

            if order is None:
                raise ValueError(f"Заказ №{order_id} не найден")

            if order.manager_id is not None:
                manager = await session.get(Manager, order.manager_id)

                return {
                    "order_id": order.id,
                    "manager_id": manager.id,
                    "manager_name": manager.name,
                    "assignment_date": order.assignment_date.isoformat(),
                    "assigned_now": False,
                }

            shifts = await self._get_shifts(session, today, tomorrow)

            last_positions = await self._get_last_positions(session, today, tomorrow)

            decision = self.selection_rule(shifts, last_positions, assignment_datetime)

            if not any(
                shift.manager_id == decision.manager_id
                and shift.work_date == decision.work_date
                for shift in shifts
            ):
                raise ValueError(
                    "Правило выбрало менеджера без подходящей записи в графике"
                )

            queue_statement = insert(AssignmentQueue).values(
                work_date=decision.work_date, last_manager_id=decision.manager_id
            )

            queue_statement = queue_statement.on_conflict_do_update(
                index_elements=["work_date"],
                set_={"last_manager_id": decision.manager_id},
            )

            await session.execute(queue_statement)

            order.manager_id = decision.manager_id
            order.assignment_date = decision.work_date
            order.assigned_at = assigned_at_utc

            assignment = {
                "order_id": order.id,
                "manager_id": decision.manager_id,
                "manager_name": decision.manager_name,
                "assignment_date": decision.work_date.isoformat(),
                "assigned_now": True,
            }

        return assignment

    async def _get_shifts(
        self, session: AsyncSession, today: date, tomorrow: date
    ) -> list[ManagerShiftData]:
        query = (
            select(
                Manager.id,
                Manager.name,
                Manager.queue_position,
                ManagerShift.work_date,
                ManagerShift.start_time,
                ManagerShift.end_time,
            )
            .join(ManagerShift, ManagerShift.manager_id == Manager.id)
            .where(
                Manager.is_active.is_(True),
                ManagerShift.work_date.in_([today, tomorrow]),
            )
        )

        result = await session.execute(query)

        return [
            ManagerShiftData(
                manager_id=row.id,
                manager_name=row.name,
                queue_position=row.queue_position,
                work_date=row.work_date,
                start_time=row.start_time,
                end_time=row.end_time,
            )
            for row in result.all()
        ]

    async def _get_last_positions(
        self, session: AsyncSession, today: date, tomorrow: date
    ) -> dict[date, int]:
        query = (
            select(AssignmentQueue.work_date, Manager.queue_position)
            .outerjoin(Manager, Manager.id == AssignmentQueue.last_manager_id)
            .where(AssignmentQueue.work_date.in_([today, tomorrow]))
        )

        result = await session.execute(query)

        return {
            row.work_date: (row.queue_position if row.queue_position is not None else 0)
            for row in result.all()
        }
