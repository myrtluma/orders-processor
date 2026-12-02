"""Подготовка предварительного нормализованного эталона
без извлечения сущностей и записи в БД.
"""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from copy import deepcopy
from jsonschema import ValidationError

from app.entities import EntityRegistry
from app.extraction.normalization import OrderNormalizer, is_valid_normalized_phone
from app.extraction.validation import OrderValidator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "results/dataset_preparation/orders_raw.jsonl"
DEFAULT_NORMALIZED = DEFAULT_RAW.with_name("orders_normalized.jsonl")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        records = [json.loads(line) for line in file if line.strip()]
    ids = [r["example_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Повторяющиеся example_id")
    return records


def fingerprint(record):
    return hashlib.sha256(
        json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare(records, normalizer, validator):
    output, audit = [], []
    for record in records:
        orders = []
        issues = []
        for index, raw in enumerate(record["expected"]["orders"]):
            normalized = normalizer.normalize(deepcopy(raw), record["messages"])
            orders.append(normalized)
            fields = [
                k
                for k, v in raw.items()
                if v
                and k not in ("comment", "source_message_ids")
                and not normalized.get(k)
            ]
            if fields:
                issues.append(
                    {
                        "order_index": index,
                        "code": "unresolved_fields",
                        "fields": fields,
                    }
                )
            if normalized.get("comment") != raw.get("comment"):
                issues.append({"order_index": index, "code": "comment_changed"})
            if not any(lead["phones"] for lead in normalized["leads"]):
                issues.append(
                    {"order_index": index, "code": "missing_phone_in_annotated_order"}
                )
            elif any(
                not is_valid_normalized_phone(phone)
                for lead in normalized["leads"]
                for phone in lead["phones"]
            ):
                issues.append(
                    {"order_index": index, "code": "invalid_phone_in_annotated_order"}
                )
            try:
                validator.validate(normalized, record["messages"])
            except (ValueError, ValidationError) as error:
                issues.append(
                    {
                        "order_index": index,
                        "code": "validation_error",
                        "error": str(error),
                    }
                )
        # Never turn an annotated positive example into an artificial negative.
        output.append(
            {
                **record,
                "expected": {"orders": orders},
                "raw_sha256": fingerprint(record),
                "reference_status": "provisional",
                "review_issues": issues,
            }
        )
        if issues:
            audit.append({"example_id": record["example_id"], "issues": issues})
    return output, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_NORMALIZED)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Нельзя перезаписывать Raw датасет")
    registry = EntityRegistry()
    records, audit = prepare(
        read_jsonl(args.input), OrderNormalizer(registry), OrderValidator(registry)
    )
    write_jsonl(args.output, records)
    report = {
        "examples": len(records),
        "orders": sum(len(r["expected"]["orders"]) for r in records),
        "examples_with_review_issues": len(audit),
        "issues_by_code": dict(Counter(i["code"] for r in audit for i in r["issues"])),
        "reference_status": "provisional",
        "review": audit,
    }
    path = args.output.with_name("normalization_audit.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "review"},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Результат: {args.output}\nОтчет: {path}")


if __name__ == "__main__":
    main()
