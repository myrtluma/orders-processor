"""Convert the common Excel annotation format to one context-level JSONL.

No network, no production database, no changes to the source workbooks.
Only structurally consistent examples are included in the JSONL; the audit
lists excluded examples and explicit assumptions used for missing source IDs.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime, time
from pathlib import Path

from openpyxl import load_workbook

from app.time_utils import MOSCOW_TIMEZONE

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "standard_template": "standard_templates.xlsx",
    "nonstandard_template": "nonstandard_templates.xlsx",
    "free_form": "free_form.xlsx",
}
FIELDS = {
    "EVENT_TYPE": "event_type",
    "EVENT_DATE": "event_date",
    "EVENT_TIME": "event_time",
    "REGION": "region",
    "CITY": "city",
    "GUEST_COUNT": "guest_count",
    "AGENT_ID": "agent_id",
    "AGENT_NAME": "agent_name",
    "CELEBRANT": "celebrants",
    "OCCASION_DATE": "occasion_date",
    "ORDER_TAG": "order_tags",
}
REQUIRED = {
    "ID сообщения",
    "Дата сообщения",
    "Время сообщения",
    "Текст сообщения",
    "Тип сообщения",
    "ID контекста",
    "ID заказа",
    "ID исходных сообщений",
    "Подтип шаблона",
    "LEADS",
    "LEAD_NAME",
    "LEAD_PHONE",
    "Комментарий",
    *FIELDS,
}


def as_id(value):
    if isinstance(value, bool) or value is None:
        raise ValueError("Отсутствует или некорректен ID")
    number = int(value)
    if number < 1 or float(value) != number:
        raise ValueError("ID должен быть положительным целым числом")
    return number


def source_ids(value):
    if value is None or value == "":
        return []
    return list(dict.fromkeys(as_id(part.strip()) for part in str(value).split(",")))


def as_text(value):
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (date, time, datetime)):
        raise ValueError(
            "Сущность записана как дата/время Excel, исходный текст не гарантирован"
        )
    value = str(value).strip()
    return value or None


def values(value, column=None):
    value = as_text(value)
    if value is None:
        return []
    # The current annotation uses comma+space for independent values.
    # Do not split dates 11,11,2026 or time 13,30-14.30.
    return [part.strip() for part in re.split(r",\s+", value) if part.strip()]


def parse_datetime(row):
    d, t = row["Дата сообщения"], row["Время сообщения"]
    if isinstance(d, datetime):
        d = d.date()
    elif isinstance(d, str):
        d = date.fromisoformat(d)
    if isinstance(t, datetime):
        t = t.time()
    elif isinstance(t, str):
        t = time.fromisoformat(t)
    if not isinstance(d, date) or not isinstance(t, time):
        raise ValueError("Отсутствует дата или время сообщения")
    return datetime.combine(d, t).replace(tzinfo=MOSCOW_TIMEZONE).isoformat()


def read_rows(path, message_type):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        iterator = workbook.active.iter_rows(values_only=True)
        headers = tuple(next(iterator))
        if REQUIRED - set(headers):
            raise ValueError(
                f"{path.name}: отсутствуют столбцы {sorted(REQUIRED-set(headers))}"
            )
        for row_number, cells in enumerate(iterator, 2):
            if not any(value is not None for value in cells):
                continue
            row = dict(zip(headers, (*cells, *([None] * len(headers)))))
            if row["Тип сообщения"] != message_type:
                raise ValueError(
                    f"{path.name}, строка {row_number}: неверный тип сообщения"
                )
            row["ID сообщения"] = as_id(row["ID сообщения"])
            for field in ("ID заказа", "ID контекста"):
                if row[field] is not None:
                    row[field] = as_id(row[field])
            row["_row"] = row_number
            yield row
    finally:
        workbook.close()


def single_annotation(rows, column, parse):
    result = []
    for row in rows:
        item = parse(row[column])
        if item is not None and item != [] and item not in result:
            result.append(item)
    if len(result) > 1:
        raise ValueError(f"Разная разметка одного заказа в столбце {column}")
    return result[0] if result else parse(None)


def parse_leads(value):
    if value is None or value == "":
        return []
    data = json.loads(value)
    if not isinstance(data, list):
        raise ValueError("LEADS должен быть массивом")
    for lead in data:
        if not isinstance(lead, dict) or set(lead) != {"name", "phones"}:
            raise ValueError("Некорректная структура LEADS")
        name, phones = lead["name"], lead["phones"]
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("Некорректное имя LEADS")
        if not isinstance(phones, list) or not all(
            isinstance(p, str) and p.strip() for p in phones
        ):
            raise ValueError("Некорректные телефоны LEADS")
        if not name and not phones:
            raise ValueError("Пустой лид")
    return data


def make_order(rows, message_ids, warnings):
    order_id = rows[0]["ID заказа"]
    refs = single_annotation(rows, "ID исходных сообщений", source_ids)
    if not refs:
        refs = list(dict.fromkeys(row["ID сообщения"] for row in rows))
        warnings.append({"order_id": order_id, "code": "source_ids_from_order_rows"})
    missing = sorted(set(refs) - set(message_ids))
    if missing:
        raise ValueError(f"Заказ {order_id}: ID вне контекста: {missing}")
    own = {row["ID сообщения"] for row in rows}
    if own - set(refs):
        raise ValueError(
            f"Заказ {order_id}: строки заказа отсутствуют в ID исходных сообщений: "
            f"{sorted(own - set(refs))}"
        )
    leads = single_annotation(rows, "LEADS", parse_leads)
    names = single_annotation(rows, "LEAD_NAME", values)
    phones = single_annotation(rows, "LEAD_PHONE", values)
    if set(names) != {lead["name"] for lead in leads if lead["name"]}:
        raise ValueError(f"Заказ {order_id}: расхождение LEAD_NAME и LEADS")
    if set(phones) != {p for lead in leads for p in lead["phones"]}:
        raise ValueError(f"Заказ {order_id}: расхождение LEAD_PHONE и LEADS")
    order = {
        "source_message_ids": [i for i in message_ids if i in refs],
        "leads": leads,
    }
    for column, field in FIELDS.items():
        order[field] = single_annotation(rows, column, values)
    order["comment"] = single_annotation(rows, "Комментарий", as_text)
    return order


def prepare(dataset_dir):
    examples, issues, warnings = [], [], []
    stats = {}
    for message_type, filename in DATASETS.items():
        rows = list(read_rows(dataset_dir / filename, message_type))
        groups = defaultdict(list)
        order_groups = defaultdict(set)
        for row in rows:
            context_id = row["ID контекста"]
            key = (
                ("context", context_id)
                if context_id is not None
                else ("message", row["ID сообщения"])
            )
            groups[key].append(row)
            if row["ID заказа"] is not None:
                order_groups[row["ID заказа"]].add(key)
        counts = Counter(
            messages=len({r["ID сообщения"] for r in rows}),
            rows=len(rows),
            examples=len(groups),
            annotated_orders=len(order_groups),
        )
        for (kind, identifier), group in groups.items():
            label = f"{message_type}:{kind}:{identifier}"
            try:
                messages = {}
                grouped_orders = defaultdict(list)
                for row in group:
                    mid = row["ID сообщения"]
                    if (
                        not isinstance(row["Текст сообщения"], str)
                        or not row["Текст сообщения"].strip()
                    ):
                        raise ValueError(f"Пустое сообщение {mid}")
                    message = {
                        "id": mid,
                        "message_datetime": parse_datetime(row),
                        "text": row["Текст сообщения"],
                    }
                    if mid in messages and messages[mid] != message:
                        raise ValueError(f"Разный текст или дата для ID {mid}")
                    messages[mid] = message
                    oid = row["ID заказа"]
                    if oid is not None:
                        if len(order_groups[oid]) != 1:
                            raise ValueError(
                                f"Заказ {oid} разбит на несколько контекстов"
                            )
                        grouped_orders[oid].append(row)
                    elif any(
                        row[c] not in (None, "")
                        for c in (
                            *FIELDS,
                            "LEADS",
                            "LEAD_NAME",
                            "LEAD_PHONE",
                            "Комментарий",
                        )
                    ):
                        raise ValueError(f"Размеченные сущности без ID заказа: {mid}")
                ordered = sorted(
                    messages.values(), key=lambda m: (m["message_datetime"], m["id"])
                )
                mids = [m["id"] for m in ordered]
                local_warnings = []
                orders = [
                    make_order(rs, mids, local_warnings)
                    for rs in grouped_orders.values()
                ]
                orders.sort(key=lambda o: mids.index(o["source_message_ids"][0]))
                examples.append(
                    {
                        "example_id": label,
                        "message_type": message_type,
                        "context_id": identifier if kind == "context" else None,
                        "messages": ordered,
                        "expected": {"orders": orders},
                    }
                )
                warnings.extend({"example_id": label, **w} for w in local_warnings)
                counts["valid_examples"] += 1
                counts["valid_orders"] += len(orders)
                counts["negative_examples"] += not bool(orders)
            except (ValueError, TypeError, KeyError) as error:
                issues.append(
                    {
                        "example_id": label,
                        "message_ids": sorted({r["ID сообщения"] for r in group}),
                        "reason": str(error),
                    }
                )
                counts["excluded_examples"] += 1
        stats[message_type] = dict(counts)
    return examples, {"statistics": stats, "excluded": issues, "warnings": warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "dataset_preparation"
    )
    args = parser.parse_args()
    examples, audit = prepare(args.datasets)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "orders_raw.jsonl").open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    (args.output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit["statistics"], ensure_ascii=False, indent=2))
    print(f"Исключено примеров: {len(audit['excluded'])}. См. audit.json")


if __name__ == "__main__":
    main()
