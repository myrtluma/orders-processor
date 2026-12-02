import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from app.application import open_application
from app.config import DATABASE_PATH, MAX_CHAT_ID
from app.max_bot.polling import poll_max
from app.max_bot.replies import watch_replies
from app.storage.replies import ReplyRepository
from app.time_utils import to_moscow_datetime


WATCH_INTERVAL_SECONDS = 1


def parse_datetime(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    to_moscow_datetime(result)
    return result


def load_messages(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(data, list):
        raise ValueError("Входной файл должен содержать список сообщений")

    required_fields = {"chat_id", "message_id", "text", "message_datetime"}
    allowed_fields = required_fields | {"sender_id"}
    messages = []

    for number, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Сообщение {number} должно быть объектом")

        missing = required_fields.difference(item)
        if missing:
            raise ValueError(
                f"Сообщение {number}: пропущены поля " + ", ".join(sorted(missing))
            )

        unknown = set(item).difference(allowed_fields)
        if unknown:
            raise ValueError(
                f"Сообщение {number}: неизвестные поля " + ", ".join(sorted(unknown))
            )

        for field in required_fields:
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(
                    f"Сообщение {number}: поле {field} " "должно быть непустой строкой"
                )

        sender_id = item.get("sender_id")

        if sender_id is not None and (
            not isinstance(sender_id, str) or not sender_id.strip()
        ):
            raise ValueError(
                f"Сообщение {number}: sender_id должен быть "
                "непустой строкой или null"
            )

        message = item.copy()
        message["sender_id"] = sender_id
        message["message_datetime"] = parse_datetime(item["message_datetime"])
        messages.append(message)

    return messages


def print_json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


async def watch_groups(application, monitor=None) -> None:
    print("Автоматическая обработка запущена. Для остановки нажми Ctrl+C.")

    loop = asyncio.get_running_loop()
    next_recovery = 0.0
    next_lifecycle = 0.0

    while True:
        messages = await application.recovery.recover_messages()
        groups = await application.recovery.recover_groups()
        assignments = []
        if groups or messages or loop.time() >= next_recovery:
            assignments = await application.recovery.recover_assignments()
            next_recovery = loop.time() + 30

        if groups or assignments or messages:
            print_json(
                {"groups": groups, "assignments": assignments, "messages": messages}
            )

        if (
            monitor is not None
            and monitor.lifecycle is not None
            and loop.time() >= next_lifecycle
        ):
            await asyncio.to_thread(monitor.refresh_lifecycle)
            next_lifecycle = loop.time() + monitor.lifecycle.config["refresh_seconds"]
        await asyncio.sleep(WATCH_INTERVAL_SECONDS)


async def run(args: argparse.Namespace) -> int:
    messages = load_messages(args.messages) if args.messages else []
    max_mode = getattr(args, "max", False)

    if max_mode and not MAX_CHAT_ID:
        raise ValueError("MAX_CHAT_ID не задан в .env")

    async with open_application(
        args.database, monitor=getattr(args, "monitor", None)
    ) as application:
        print("Восстановление прерванных обработок:")
        print_json(application.startup_report)

        if args.watch or max_mode:
            # Подбираем группы и заказы, ожидавшие обработки до запуска.
            report = await application.recovery.run_once()

            if any(report.values()):
                print_json(report)

            if max_mode:
                replies = ReplyRepository(application.orders.sessions)

                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(
                        poll_max(application.processor.messages, args.database)
                    )

                    tasks.create_task(
                        watch_groups(application, getattr(args, "monitor", None))
                    )

                    tasks.create_task(
                        watch_replies(
                            replies,
                            chat_id=MAX_CHAT_ID,
                            interval_seconds=WATCH_INTERVAL_SECONDS,
                        )
                    )
            else:
                await watch_groups(application, getattr(args, "monitor", None))

            return 0

        if args.recover:
            report = await application.recovery.run_once()

            print("\nРезультат восстановления:")
            print_json(report)

            group_errors = any(not item["success"] for item in report["groups"])

            assignment_errors = any(
                not item["success"] for item in report["assignments"]
            )

            message_errors = any(
                not item["success"] or item["result"]["assignment_error"] is not None
                for item in report["messages"]
            )

            return 1 if group_errors or assignment_errors or message_errors else 0

        group_wait = application.processor.messages.initial_wait
        had_errors = False

        messages.sort(key=lambda message: message["message_datetime"])

        for number, message in enumerate(messages, start=1):
            try:
                registration = await application.processor.messages.register(
                    **message,
                    group_wait=group_wait,
                    received_at=message["message_datetime"],
                )

            except Exception as error:
                had_errors = True
                print_json(
                    {
                        "input_number": number,
                        "message_id": message["message_id"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                continue

            print_json(
                {
                    "input_number": number,
                    "message_id": message["message_id"],
                    "sender_id": message["sender_id"],
                    "group_id": registration["group_id"],
                    "is_new": registration["is_new"],
                    "status": registration["status"],
                }
            )

        return 1 if had_errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Обработка сообщений о заказах")

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--messages",
        type=Path,
        help="Сохранить сообщения из JSON-файла и собрать их в группы",
    )

    mode.add_argument(
        "--recover",
        action="store_true",
        help="Выполнить один проход восстановления и назначения",
    )

    mode.add_argument(
        "--watch",
        action="store_true",
        help="Автоматически обрабатывать готовые группы до остановки",
    )

    mode.add_argument(
        "--max",
        action="store_true",
        help="Принимать сообщения MAX, обрабатывать заявки и отправлять ответы",
    )

    parser.add_argument(
        "--database", type=Path, default=DATABASE_PATH, help="Путь к базе данных"
    )

    parser.add_argument(
        "--metrics", action="store_true", help="Expose Prometheus metrics"
    )
    parser.add_argument("--metrics-port", type=int, default=8000)
    parser.add_argument("--metrics-host", default="0.0.0.0")
    parser.add_argument(
        "--lifecycle",
        action="store_true",
        help=(
            "Opt in to local prediction/review storage and drift monitoring (contains "
            "source data)"
        ),
    )
    parser.add_argument(
        "--lifecycle-db",
        type=Path,
        help="Separate local SQLite file for observations and reviews",
    )
    args = parser.parse_args()
    if args.lifecycle and not args.metrics:
        parser.error("--lifecycle requires --metrics")
    if args.lifecycle_db and not args.lifecycle:
        parser.error("--lifecycle-db requires --lifecycle")

    try:
        if args.metrics:
            from app.mlops.monitoring import Monitoring

            lifecycle = None
            if args.lifecycle:
                from app.mlops.lifecycle import Lifecycle
                from app.mlops.feedback import feedback_path

                lifecycle = Lifecycle(args.lifecycle_db or feedback_path(args.database))
                print(f"Local feedback database: {lifecycle.store.path}", flush=True)
            args.monitor = Monitoring(lifecycle=lifecycle)
            with args.monitor.serve(args.metrics_host, args.metrics_port):
                print(
                    f"Prometheus metrics: port {args.metrics_port}/metrics", flush=True
                )
                exit_code = asyncio.run(run(args))
        else:
            exit_code = asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nПрограмма остановлена.")
        exit_code = 0
    except ExceptionGroup as errors:
        for error in errors.exceptions:
            print(f"{type(error).__name__}: {error}")
        exit_code = 1
    except Exception as error:
        print(f"{type(error).__name__}: {error}")
        exit_code = 1

    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
