import asyncio
import json
import ssl
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app import config
from app.storage.replies import ReplyRepository
from urllib.error import URLError


MAX_MESSAGES_URL = "https://platform-api2.max.ru/messages"


def _send_reply(*, chat_id: str, source_mid: str, text: str) -> str:
    token = config.MAX_BOT_TOKEN

    if not token:
        raise ValueError("MAX_BOT_TOKEN не задан в .env")

    if chat_id != config.MAX_CHAT_ID:
        raise ValueError("Чат заказа отличается от MAX_CHAT_ID")

    certificate = config.BASE_DIR / "certs" / "russian_trusted_root_ca_pem.crt"
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=str(certificate))

    payload = {"text": text, "link": {"type": "reply", "mid": source_mid}}

    request = Request(
        MAX_MESSAGES_URL + "?" + urlencode({"chat_id": chat_id}),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": token, "Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, context=context, timeout=30) as response:
        result = json.load(response)

    return result["message"]["body"]["mid"]


async def send_order_reply(
    *, chat_id: str, source_mid: str, order_id: int, manager_name: str
) -> str:
    """Отправляет номер заказа и имя менеджера в ответ на сообщение MAX."""
    return await asyncio.to_thread(
        _send_reply,
        chat_id=chat_id,
        source_mid=source_mid,
        text=f"Заказ №{order_id}. Менеджер: {manager_name}",
    )


async def watch_replies(
    replies: ReplyRepository, *, chat_id: str, interval_seconds: float
) -> None:
    """Отправляет ответы по назначенным заказам выбранного чата."""
    while True:
        order_ids = await replies.get_pending_ids(
            chat_id, limit=config.RECOVERY_BATCH_SIZE
        )

        for order_id in order_ids:
            target = await replies.claim(order_id, chat_id)

            if target is None:
                continue

            try:
                reply_mid = await send_order_reply(**target)
            except (
                URLError,
                TimeoutError,
                ConnectionError,
                ValueError,
                KeyError,
            ) as error:
                print(
                    f"Заказ №{order_id}: подтверждение MAX не получено. "
                    f"Проверь отправку вручную. {type(error).__name__}: {error}",
                    flush=True,
                )
                continue

            await replies.mark_sent(order_id, reply_mid)
            print(f"Заказ №{order_id}: ответ отправлен в MAX.", flush=True)

        await asyncio.sleep(interval_seconds)
