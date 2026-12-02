import asyncio
from concurrent.futures import Executor
from datetime import datetime, timezone
from time import perf_counter

from app.components.interfaces import Extractor
from app.storage.assignments import AssignmentRepository
from app.storage.messages import MessageRepository
from app.storage.orders import OrderRepository
from app.time_utils import from_database_datetime, to_moscow_datetime


class MessageProcessor:
    def __init__(
        self,
        *,
        messages: MessageRepository,
        orders: OrderRepository,
        assignments: AssignmentRepository,
        extractor: Extractor,
        executor: Executor,
        classify=None,
        standard_extractor: Extractor | None = None,
        nonstandard_extractor: Extractor | None = None,
    ):
        self.messages = messages
        self.orders = orders
        self.assignments = assignments
        self.extractor = extractor
        self.executor = executor
        self.classify = classify
        self.standard_extractor = standard_extractor
        self.nonstandard_extractor = nonstandard_extractor

    async def process(
        self,
        *,
        chat_id: str,
        message_id: str,
        text: str,
        message_datetime: datetime,
        sender_id: str | None,
        assignment_datetime: datetime | None = None,
    ) -> dict:
        started = perf_counter()

        if assignment_datetime is not None:
            to_moscow_datetime(assignment_datetime)

        registration = await self.messages.register(
            chat_id=chat_id,
            message_id=message_id,
            sender_id=sender_id,
            text=text,
            message_datetime=message_datetime,
        )

        internal_message_id = registration["id"]
        claimed = await self.messages.claim(internal_message_id)

        if not claimed:
            state = await self.messages.get_state(internal_message_id)

            return await self._finish(
                state=state,
                processed_now=False,
                metadata=None,
                started=started,
                assignment_datetime=assignment_datetime,
            )

        try:
            state = await self.messages.get_state(internal_message_id)
            saved_datetime = from_database_datetime(state["message_datetime"])

            loop = asyncio.get_running_loop()

            message_type = (
                self.classify(state["text"]) if self.classify else "free_form"
            )
            if message_type == "ignored":
                extracted = {"orders": [], "metadata": {"route": "ignored"}}
            else:
                selected = {
                    "standard_template": self.standard_extractor,
                    "nonstandard_template": self.nonstandard_extractor,
                    "free_form": self.extractor,
                }[message_type]
                extracted = await loop.run_in_executor(
                    self.executor,
                    selected.extract_group,
                    [
                        {
                            "id": internal_message_id,
                            "text": state["text"],
                            "message_datetime": saved_datetime,
                        }
                    ],
                )
                extracted["metadata"]["route"] = message_type

            saved = await self.orders.save_result(
                internal_message_id, extracted["orders"]
            )

        except Exception as error:
            error_description = (
                f"{type(error).__name__}: " "не удалось извлечь или сохранить результат"
            )

            try:
                await self.messages.mark_failed(internal_message_id, error_description)
            except Exception as status_error:
                error.add_note(
                    "Не удалось сохранить статус failed: "
                    f"{type(status_error).__name__}"
                )

            raise

        return await self._finish(
            state=saved,
            processed_now=True,
            metadata=extracted["metadata"],
            started=started,
            assignment_datetime=assignment_datetime,
        )

    async def _finish(
        self,
        *,
        state: dict,
        processed_now: bool,
        metadata: dict | None,
        started: float,
        assignment_datetime: datetime | None,
    ) -> dict:
        if "order_ids" in state:
            order_ids = state["order_ids"]
        else:
            order_id = state["order_id"]
            order_ids = [order_id] if order_id is not None else []

        result = {
            "message_id": state["message_id"],
            "status": state["status"],
            "order_ids": order_ids,
            "order_id": order_ids[0] if len(order_ids) == 1 else None,
            "processed_now": processed_now,
            "manager_id": None,
            "manager_name": None,
            "assignment_date": None,
            "assigned_now": False,
            "assignment_error": None,
            "assignments": [],
            "metadata": metadata,
            "skipped_orders": state.get("skipped_orders", []),
        }

        actual_assignment_datetime = (
            assignment_datetime
            if assignment_datetime is not None
            else datetime.now(timezone.utc)
        )

        errors = []

        for order_id in order_ids:
            try:
                assignment = await self.assignments.assign(
                    order_id, actual_assignment_datetime
                )
            except Exception as error:
                description = f"{type(error).__name__}: {error}"

                result["assignments"].append(
                    {"order_id": order_id, "assignment_error": description}
                )

                errors.append(f"Заказ №{order_id}: {description}")
                continue

            result["assignments"].append(assignment)

            if assignment["assigned_now"]:
                result["assigned_now"] = True

            if len(order_ids) == 1:
                result["manager_id"] = assignment["manager_id"]
                result["manager_name"] = assignment["manager_name"]
                result["assignment_date"] = assignment["assignment_date"]

        if errors:
            result["assignment_error"] = "\n".join(errors)

        result["total_seconds"] = perf_counter() - started
        return result
