import asyncio
import json
import re
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import func, select

from app.application import open_application
from app.config import BASE_DIR, DATABASE_TIMEOUT
from app.entities import EntityRegistry
from app.extraction.configured_extractor import ConfiguredExtractor
from app.extraction.types import ProviderResponse
from app.storage.database import Database
from app.storage.models import (
    IncomingMessage,
    Manager,
    ManagerShift,
    MessageGroup,
    Order,
    OrderMessage,
)


BASE_TIME = datetime.fromisoformat("2020-11-12T10:00:00+03:00")


def make_order(ids, name, phones):
    return {
        "source_message_ids": ids,
        "leads": [{"name": name, "phones": phones}],
        "event_type": "Банкет",
        "event_date": "2020-11-15",
        "event_time": "17:00",
        "region": "Москва",
        "city": "Москва",
        "guest_count": 20,
        "agent_id": "0142",
        "agent_name": None,
        "celebrants": [],
        "occasion_date": None,
        "order_tags": [],
        "comment": None,
    }


class TestAnonymizer:
    anonymize_phones = True
    anonymize_persons = False

    def anonymize(self, text):
        replacements = {}

        def replace(match):
            marker = f"[PHONE_{len(replacements) + 1}]"
            replacements[marker] = match.group()
            return marker

        return {
            "anonymized_text": re.sub(r"7900000000[12]", replace, text),
            "replacements": replacements,
        }


class TestProvider:
    name = "gigachat"
    model = "test"

    def __init__(self):
        self.calls = 0

    def generate(self, *, prompt, input_text, schema):
        self.calls += 1
        payload = json.loads(input_text)
        messages = payload["messages"]
        ids = [message["id"] for message in messages]
        text = messages[0]["text"]
        markers = payload["available_markers"]
        assert "79000000001" not in input_text and "79000000002" not in input_text
        if text.startswith("Два заказа"):
            assert markers == ["[PHONE_1]", "[PHONE_2]"]
            orders = [
                make_order(ids, "Анна", [markers[0]]),
                make_order(ids[:1], "Иван", [markers[1]]),
            ]
        elif text == "Без телефона":
            orders = [make_order(ids, "Ольга", [])]
        else:
            orders = []
        return ProviderResponse(
            content=json.dumps({"orders": orders}, ensure_ascii=False),
            completed=True,
            finish_reason="stop",
            response_model=self.model,
            usage=None,
            estimated_cost_rub=0.0,
        )


def apply_migrations(path):
    env = os.environ.copy()
    env["DATABASE_PATH"] = str(path)
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=BASE_DIR,
        env=env,
        check=True,
    )


async def load_schedule(database):
    async with database.sessions.begin() as session:
        session.add_all(
            [
                Manager(id=1, name="Менеджер 1", queue_position=1),
                Manager(id=2, name="Менеджер 2", queue_position=2),
            ]
        )
        await session.flush()
        session.add_all(
            [
                ManagerShift(
                    manager_id=i,
                    work_date=BASE_TIME.date(),
                    start_time=BASE_TIME.time().replace(hour=9),
                    end_time=BASE_TIME.time().replace(hour=22),
                )
                for i in (1, 2)
            ]
        )


async def run_check(path):
    database = Database(path, DATABASE_TIMEOUT)
    try:
        await load_schedule(database)
        provider = TestProvider()
        extractor = ConfiguredExtractor(
            provider=provider,
            registry=EntityRegistry(),
            prompt_name="free_form",
            entity_set="new_order",
            anonymizer=TestAnonymizer(),
        )
        async with open_application(path, extractor=extractor) as application:
            messages = application.processor.messages

            async def add(mid, sender, seconds, text="Служебное", chat="test"):
                timestamp = BASE_TIME + timedelta(seconds=seconds)
                return await messages.register(
                    chat_id=chat,
                    message_id=mid,
                    sender_id=sender,
                    text=text,
                    message_datetime=timestamp,
                    group_wait=messages.initial_wait,
                    received_at=timestamp,
                )

            first = await add("1", "A", 0, "Два заказа 79000000001, 79000000002")
            other = await add("2", "B", 10, "Без телефона")
            second = await add("3", "A", 50, "Уточнение")
            third = await add("4", "A", 81)
            another_chat = await add("5", "A", 82, chat="other")
            unknown = await add("6", None, 83)
            unknown2 = await add("7", None, 84)
            assert first["group_id"] == second["group_id"]
            assert (
                len(
                    {
                        first["group_id"],
                        other["group_id"],
                        third["group_id"],
                        another_chat["group_id"],
                        unknown["group_id"],
                        unknown2["group_id"],
                    }
                )
                == 6
            )

            cap = await add("cap0", "C", 300)
            for offset in (50, 75, 100, 125, 150, 175):
                item = await add(f"cap{offset}", "C", 300 + offset)
                assert item["group_id"] == cap["group_id"]
            after_cap = await add("cap180", "C", 480)
            assert after_cap["group_id"] != cap["group_id"]

            async with database.sessions() as session:
                first_group = await session.get(MessageGroup, first["group_id"])
                cap_group = await session.get(MessageGroup, cap["group_id"])
                utc_start = BASE_TIME.astimezone(timezone.utc).replace(tzinfo=None)
                assert first_group.ready_at == utc_start + timedelta(seconds=80)
                assert cap_group.ready_at == utc_start + timedelta(seconds=480)
            print("PASS: отправители, чаты, интервалы 60/30/180")

            results = await application.recovery.recover_groups()
            assert len(results) == 8 and all(
                item["success"] for item in results
            ), results
            results_by_id = {item["group_id"]: item["result"] for item in results}
            saved = results_by_id[first["group_id"]]
            skipped = results_by_id[other["group_id"]]
            assert len(saved["order_ids"]) == 2
            assert skipped["order_ids"] == []
            assert skipped["skipped_orders"] == []
            assert skipped["status"] == "not_order"
            assert skipped["metadata"]["skip_reason"] == "no_phone_markers"
            for index, order_id in enumerate(saved["order_ids"], 1):
                order = await application.orders.get(order_id)
                assert order["source_message_id"] == first["id"]
                assert order["leads"][0]["phones"] == [f"7900000000{index}"]
                expected = make_order(
                    [first["id"], second["id"]] if index == 1 else [first["id"]],
                    "Анна" if index == 1 else "Иван",
                    [f"7900000000{index}"],
                )
                assert all(order[key] == value for key, value in expected.items())
            print(
                "PASS: два заказа из одного сообщения, все новые сущности, запрет "
                "регистрации без телефона"
            )

            assignments = await application.recovery.recover_assignments(BASE_TIME)
            assert len(assignments) == 2 and all(
                item["success"] for item in assignments
            )
            assert [item["assignment"]["manager_id"] for item in assignments] == [1, 2]
            print("PASS: назначение менеджеров по действующим правилам")

            calls = provider.calls
            repeated = await add("1", "A", 0, "Два заказа 79000000001, 79000000002")
            assert repeated["is_new"] is False
            assert await application.recovery.recover_groups() == []
            assert await application.recovery.recover_assignments(BASE_TIME) == []
            assert provider.calls == calls
            async with database.sessions() as session:
                assert (
                    await session.scalar(select(func.count()).select_from(Order)) == 2
                )
                assert (
                    await session.scalar(select(func.count()).select_from(OrderMessage))
                    == 3
                )
                state = await session.get(IncomingMessage, other["id"])
                assert state.status == "not_order"
                assert state.error_message is None
            print("PASS: повторные сообщения не создают дубли")

            context = await add("route-start", "D", 600, "Свободная форма")
            ignored = await add(
                "route-ignored", "D", 610, "Заказ записан; Новая заявка от ЕСК"
            )
            strict = await add(
                "route-strict",
                "D",
                620,
                "Проект: Новый проект (№111)\nНомер звонящего: 79001112233",
            )
            nonstandard = await add("route-ns", "D", 630, "Тип заказа: Банкет\nОтд. 2")
            assert all(
                item["group_id"] is None for item in (ignored, strict, nonstandard)
            )
            async with database.sessions() as session:
                group = await session.get(MessageGroup, context["group_id"])
                assert group.ready_at == utc_start + timedelta(seconds=660)
            continuation = await add("route-end", "D", 645, "Уточнение")
            assert continuation["group_id"] == context["group_id"]
            async with database.sessions() as session:
                group = await session.get(MessageGroup, context["group_id"])
                assert group.ready_at == utc_start + timedelta(seconds=675)
            # Immediate messages use the recovery service without joining a group.
            calls = provider.calls
            immediate = await application.recovery.recover_messages()
            assert len(immediate) == 3 and all(
                item["success"] for item in immediate
            ), immediate
            by_id = {item["message_id"]: item["result"] for item in immediate}
            assert by_id[ignored["id"]]["status"] == "not_order"
            assert by_id[ignored["id"]]["metadata"]["route"] == "ignored"
            assert by_id[strict["id"]]["metadata"]["provider"] == "python"
            assert len(by_id[strict["id"]]["order_ids"]) == 1
            assert (
                by_id[nonstandard["id"]]["metadata"]["route"] == "nonstandard_template"
            )
            assert by_id[nonstandard["id"]]["status"] == "not_order"
            assert (
                by_id[nonstandard["id"]]["metadata"]["skip_reason"]
                == "no_phone_markers"
            )
            assert provider.calls == calls
            assert await application.recovery.recover_messages() == []
            print(
                "PASS: маршрутизация, исключение шаблонов из контекста, немедленная "
                "обработка без таймера"
            )

    finally:
        await database.close()


def main():
    with TemporaryDirectory(prefix="orders_pipeline_check_") as folder:
        path = Path(folder) / "orders.db"
        apply_migrations(path)
        asyncio.run(run_check(path))
    print("Все проверки пройдены. GigaChat API не вызывался.")


if __name__ == "__main__":
    main()
