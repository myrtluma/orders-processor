import asyncio
import json
import ssl
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app import config
from app.max_bot.messages import register_max_message
from app.storage.messages import MessageRepository


MAX_UPDATES_URL = "https://platform-api2.max.ru/updates"
POLL_TIMEOUT_SECONDS = 15
RETRY_DELAY_SECONDS = 5


async def poll_max(messages: MessageRepository, database_path: Path) -> None:
    """Получает новые сообщения из MAX и передает их на регистрацию."""
    token = config.MAX_BOT_TOKEN
    chat_id = config.MAX_CHAT_ID

    if not token or not chat_id:
        raise ValueError("Проверь MAX_BOT_TOKEN и MAX_CHAT_ID в .env")

    certificate = config.BASE_DIR / "certs" / "russian_trusted_root_ca_pem.crt"
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=str(certificate))

    group_wait = messages.initial_wait

    # Сохраняем позицию чтения отдельно для каждой базы, группы и токена.
    token_tag = sha256(token.encode("utf-8")).hexdigest()[:16]
    database_path = Path(database_path).resolve()
    marker_path = database_path.with_name(
        f"{database_path.name}.max.{chat_id}.{token_tag}.marker"
    )

    marker = (
        int(marker_path.read_text(encoding="ascii")) if marker_path.exists() else None
    )

    def get_updates(current_marker: int | None) -> dict:
        params = {"timeout": POLL_TIMEOUT_SECONDS, "types": "message_created"}

        if current_marker is not None:
            params["marker"] = current_marker

        request = Request(
            MAX_UPDATES_URL + "?" + urlencode(params), headers={"Authorization": token}
        )

        with urlopen(
            request, context=context, timeout=POLL_TIMEOUT_SECONDS + 10
        ) as response:
            return json.load(response)

    print(f"Прием сообщений MAX запущен. Чат: {chat_id}", flush=True)

    while True:
        try:
            # Во время ожидания ответа MAX программа может обрабатывать группы.
            data = await asyncio.to_thread(get_updates, marker)

        except HTTPError as error:
            if error.code != 429 and not 500 <= error.code < 600:
                raise RuntimeError(f"MAX отклонил запрос: HTTP {error.code}") from error

            print(
                f"MAX: HTTP {error.code}. "
                f"Повтор через {RETRY_DELAY_SECONDS} секунд.",
                flush=True,
            )
            await asyncio.sleep(RETRY_DELAY_SECONDS)
            continue

        except URLError as error:
            if isinstance(error.reason, ssl.SSLCertVerificationError):
                raise RuntimeError("Не удалось проверить сертификат MAX") from error

            print(
                f"Ошибка соединения с MAX: {error.reason}. "
                f"Повтор через {RETRY_DELAY_SECONDS} секунд.",
                flush=True,
            )
            await asyncio.sleep(RETRY_DELAY_SECONDS)
            continue

        except TimeoutError:
            print(
                "Истекло время ожидания ответа MAX. "
                f"Повтор через {RETRY_DELAY_SECONDS} секунд.",
                flush=True,
            )
            await asyncio.sleep(RETRY_DELAY_SECONDS)
            continue

        for update in data["updates"]:
            saved = await register_max_message(
                update, messages=messages, chat_id=chat_id, group_wait=group_wait
            )

            if saved is not None and saved["is_new"]:
                print(
                    f"MAX: сохранено сообщение {saved['id']}, "
                    f"группа {saved['group_id']}",
                    flush=True,
                )

        # Сдвигаем позицию только после успешной обработки всего ответа.
        next_marker = data["marker"]

        if next_marker is not None and next_marker != marker:
            temporary_path = marker_path.with_suffix(".tmp")
            temporary_path.write_text(str(next_marker), encoding="ascii")
            temporary_path.replace(marker_path)
            marker = next_marker
