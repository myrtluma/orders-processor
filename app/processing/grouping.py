import asyncio
from concurrent.futures import Executor

from app.components.interfaces import Extractor
from app.storage.orders import OrderRepository
from app.time_utils import from_database_datetime


def extract_group_order(messages: list[dict], extractor: Extractor) -> dict:
    input_messages = [
        {
            "id": message["id"],
            "text": message["text"],
            "message_datetime": from_database_datetime(message["message_datetime"]),
        }
        for message in messages
    ]

    return extractor.extract_group(input_messages)


async def process_claimed_group(
    group: dict, *, extractor: Extractor, executor: Executor, orders: OrderRepository
) -> dict:
    loop = asyncio.get_running_loop()

    extracted = await loop.run_in_executor(
        executor, extract_group_order, group["messages"], extractor
    )

    saved = await orders.save_group_result(group["group_id"], extracted["orders"])

    return {**saved, "metadata": extracted["metadata"]}
