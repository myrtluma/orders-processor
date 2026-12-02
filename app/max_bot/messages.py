from datetime import datetime, timedelta, timezone

from app.storage.messages import MessageRepository


async def register_max_message(
    update: dict, *, messages: MessageRepository, chat_id: str, group_wait: timedelta
) -> dict | None:
    """Сохраняет текстовое сообщение пользователя из выбранной группы MAX."""
    if update.get("update_type") != "message_created":
        return None

    message = update["message"]
    recipient = message["recipient"]

    if recipient.get("chat_type") != "chat":
        return None

    if str(recipient["chat_id"]) != chat_id:
        return None

    sender = message.get("sender") or {}

    if sender.get("is_bot"):
        return None

    body = message["body"]
    text = body.get("text")

    if not isinstance(text, str) or not text.strip():
        return None

    sender_id = sender.get("user_id")
    message_datetime = datetime.fromtimestamp(
        message["timestamp"] / 1000, tz=timezone.utc
    )

    return await messages.register(
        chat_id=chat_id,
        message_id=body["mid"],
        sender_id=str(sender_id) if sender_id is not None else None,
        text=text,
        message_datetime=message_datetime,
        group_wait=group_wait,
    )
