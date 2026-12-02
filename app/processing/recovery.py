from datetime import datetime, timezone

from app.extraction.types import ExtractionError
from app.processing.grouping import process_claimed_group
from app.processing.messages import MessageProcessor
from app.storage.assignments import AssignmentRepository
from app.storage.orders import OrderRepository
from app.storage.recovery import RecoveryRepository
from app.time_utils import from_database_datetime


class RecoveryService:
    def __init__(
        self,
        *,
        repository: RecoveryRepository,
        orders: OrderRepository,
        assignments: AssignmentRepository,
        processor: MessageProcessor,
        batch_size: int,
    ):
        if batch_size < 1:
            raise ValueError("Размер группы должен быть не меньше 1")

        self.repository = repository
        self.orders = orders
        self.assignments = assignments
        self.processor = processor
        self.batch_size = batch_size

    async def recover_assignments(
        self, assignment_datetime: datetime | None = None
    ) -> list[dict]:
        order_ids = await self.orders.get_unassigned_ids(self.batch_size)
        results = []

        for order_id in order_ids:
            try:
                assignment = await self.assignments.assign(
                    order_id, assignment_datetime or datetime.now(timezone.utc)
                )

            except Exception as error:
                results.append(
                    {
                        "order_id": order_id,
                        "success": False,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )

            else:
                results.append(
                    {"order_id": order_id, "success": True, "assignment": assignment}
                )

        return results

    async def recover_messages(self) -> list[dict]:
        messages = await self.repository.get_pending_messages(self.batch_size)

        results = []

        for message in messages:
            internal_message_id = message["id"]

            if message["status"] == "failed":
                prepared = await self.repository.prepare_retry(internal_message_id)

                if not prepared:
                    continue

            message_datetime = from_database_datetime(message["message_datetime"])

            try:
                result = await self.processor.process(
                    chat_id=message["chat_id"],
                    message_id=message["message_id"],
                    sender_id=message["sender_id"],
                    text=message["text"],
                    message_datetime=message_datetime,
                )

            except Exception as error:
                metadata = (
                    error.metadata if isinstance(error, ExtractionError) else None
                )

                results.append(
                    {
                        "message_id": internal_message_id,
                        "success": False,
                        "error_type": type(error).__name__,
                        "error": "Не удалось обработать сообщение",
                        "metadata": metadata,
                    }
                )

            else:
                results.append(
                    {
                        "message_id": internal_message_id,
                        "success": True,
                        "result": result,
                    }
                )

        return results

    async def recover_groups(self) -> list[dict]:
        results = []

        for _ in range(self.batch_size):
            group = await self.repository.claim_group()

            if group is None:
                break

            group_id = group["group_id"]

            try:
                saved = await process_claimed_group(
                    group,
                    extractor=self.processor.extractor,
                    executor=self.processor.executor,
                    orders=self.orders,
                )

            except Exception as error:
                description = (
                    f"{type(error).__name__}: " "не удалось обработать группу сообщений"
                )

                await self.repository.record_group_error(group_id, description)

                results.append(
                    {
                        "group_id": group_id,
                        "success": False,
                        "error_type": type(error).__name__,
                        "error": description,
                        "metadata": (
                            error.metadata
                            if isinstance(error, ExtractionError)
                            else None
                        ),
                    }
                )

            else:
                results.append({"group_id": group_id, "success": True, "result": saved})

        return results

    async def run_once(self) -> dict:
        messages = await self.recover_messages()
        groups = await self.recover_groups()
        assignments = await self.recover_assignments()

        return {"groups": groups, "assignments": assignments, "messages": messages}
