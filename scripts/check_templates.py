import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

from openpyxl import load_workbook

from app.configuration import ConfigurationLoader
from app.templates.detection import create_classifier
from app.templates.extractor import StandardTemplateExtractor
from app.time_utils import MOSCOW_TIMEZONE


DATASET = Path(__file__).resolve().parents[1] / "datasets" / "standard_templates.xlsx"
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
    "Комментарий": "comment",
}
LABELS = ["LEAD_NAME", "LEAD_PHONE", *FIELDS]


def split_values(value):
    return (
        [part.strip() for part in str(value).split(",") if part.strip()]
        if value is not None
        else []
    )


def comparable(label, value, reference):
    return str(value).strip()


def expected_fields(row):
    return {
        label: (
            split_values(row[label])
            if label != "Комментарий"
            else [str(row[label])] if row[label] is not None else []
        )
        for label in LABELS
    }


def actual_fields(order):
    result = {
        "LEAD_NAME": [lead["name"] for lead in order["leads"] if lead["name"]],
        "LEAD_PHONE": [phone for lead in order["leads"] for phone in lead["phones"]],
    }
    for label, field in FIELDS.items():
        value = order[field]
        result[label] = (
            value if isinstance(value, list) else [] if value is None else [value]
        )
    return result


def load_rows(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.active.iter_rows(values_only=True)
        headers = next(rows)
        required = {
            "ID сообщения",
            "Дата сообщения",
            "Время сообщения",
            "Текст сообщения",
            "Тип сообщения",
            "Подтип шаблона",
            "ID исходных сообщений",
            *LABELS,
        }
        missing = required - set(headers)
        if missing:
            raise ValueError(f"Нет столбцов: {sorted(missing)}")
        return [
            dict(zip(headers, row)) for row in rows if any(v is not None for v in row)
        ]
    finally:
        workbook.close()


def metrics(counts):
    tp, fp, fn = counts
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    return precision, recall, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, help="Количество сообщений; без параметра — все"
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit должен быть больше нуля")
    rows = load_rows(args.dataset)
    if args.limit is not None:
        # Round-robin across subtypes, so the first ten include all three.
        groups = {
            kind: [r for r in rows if r["Подтип шаблона"] == kind]
            for kind in dict.fromkeys(r["Подтип шаблона"] for r in rows)
        }
        rows = [
            group[i]
            for i in range(max(map(len, groups.values()), default=0))
            for group in groups.values()
            if i < len(group)
        ][: args.limit]
    if not rows:
        raise ValueError("Датасет пуст")
    config = ConfigurationLoader()
    classifier = create_classifier(config)
    extractor = StandardTemplateExtractor(config.entities, "new_order", classifier)
    scores = {label: [0, 0, 0] for label in LABELS if label != "Комментарий"}
    passed = type_ok = subtype_ok = errors = 0
    elapsed = 0.0
    for row in rows:
        message_id = int(row["ID сообщения"])
        text = row["Текст сообщения"]
        reference = datetime.fromisoformat(
            f"{str(row['Дата сообщения'])[:10]}T{row['Время сообщения']}"
        ).replace(tzinfo=MOSCOW_TIMEZONE)
        expected = expected_fields(row)
        expected_type = row["Тип сообщения"]
        expected_subtype = row["Подтип шаблона"]
        started = perf_counter()
        actual_type = classifier.classify(text)
        actual_subtype = classifier.standard_format(text)
        type_ok += actual_type == expected_type
        subtype_ok += actual_subtype == expected_subtype
        differences = {}
        if actual_type != expected_type:
            differences["Тип сообщения"] = [expected_type, actual_type]
        if actual_subtype != expected_subtype:
            differences["Подтип шаблона"] = [expected_subtype, actual_subtype]
        try:
            orders = extractor.extract_group(
                [{"id": message_id, "text": text, "message_datetime": reference}]
            )["orders"]
            if len(orders) != 1:
                raise ValueError(f"Ожидался один заказ, получено {len(orders)}")
            actual = actual_fields(orders[0])
            expected_ids = [int(x) for x in split_values(row["ID исходных сообщений"])]
            if orders[0]["source_message_ids"] != expected_ids:
                differences["ID исходных сообщений"] = [
                    expected_ids,
                    orders[0]["source_message_ids"],
                ]
        except Exception as exc:
            errors += 1
            actual = {label: [] for label in LABELS}
            differences["Ошибка обработки"] = str(exc)
        elapsed += perf_counter() - started
        for label in LABELS:
            exp = Counter(comparable(label, v, reference) for v in expected[label])
            got = Counter(comparable(label, v, reference) for v in actual[label])
            if exp != got:
                differences[label] = {
                    "expected": expected[label],
                    "actual": actual[label],
                }
            if label in scores:
                scores[label][0] += sum((exp & got).values())
                scores[label][1] += sum((got - exp).values())
                scores[label][2] += sum((exp - got).values())
        passed += not differences
        if args.limit is not None or differences:
            print(f'\n{"=" * 70}\nID: {message_id} | {expected_subtype}')
            print("Исходный текст:\n" + text)
            print("Эталон:\n" + json.dumps(expected, ensure_ascii=False, indent=2))
            print("Результат:\n" + json.dumps(actual, ensure_ascii=False, indent=2))
            print(
                "FAIL:\n" + json.dumps(differences, ensure_ascii=False, indent=2)
                if differences
                else "PASS"
            )
    total = len(rows)
    print("Режим оценки: RAW (без нормализации)")
    print(f"\nКлассификация: {type_ok}/{total} ({type_ok/total:.2%})")
    print(f"Подтип: {subtype_ok}/{total} ({subtype_ok/total:.2%})")
    print(f"Exact Match: {passed}/{total} ({passed/total:.2%})")
    print(f"Ошибки обработки: {errors}")
    print(f"Среднее время: {elapsed / total * 1000:.2f} мс")
    print("\nМетка                 Precision    Recall        F1")
    for label, counts in [
        *scores.items(),
        ("MICRO", [sum(c[i] for c in scores.values()) for i in range(3)]),
    ]:
        if sum(counts):
            p, r, f = metrics(counts)
            print(f"{label:20} {p:10.2%} {r:10.2%} {f:10.2%}")
        else:
            print(f"{label:20} нет примеров")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
