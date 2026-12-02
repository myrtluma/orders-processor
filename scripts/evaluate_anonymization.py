"""Evaluate production anonymization locally, without GigaChat, MAX or database writes.

The order dataset is a partial PII reference. Exact Precision/F1 are calculated
only on independently reviewed complete message annotations (optional).
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from app import config
from app.anonymization.markers import MARKER_PATTERN, anonymize_group, restore_text
from app.anonymization.pipeline import MessageAnonymizer
from scripts.prepare_normalized import DEFAULT_RAW, read_jsonl, write_jsonl

TYPES = ("standard_template", "nonstandard_template", "free_form")
ENTITIES = ("PHONE", "PERSON")
DEFAULT_REPORT = DEFAULT_RAW.parent.parent / "anonymization" / "report.json"
HORIZONTAL = r"[ \t\u00a0\u202f]"
PHONE_SEPARATOR = r"[ \t\u00a0\u202f().\-–—‑−]*"


def as_list(value):
    return value if isinstance(value, list) else [] if value is None else [value]


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def annotation_values(record):
    """Use only explicitly annotated contact/agent/celebrant values, not guesses."""
    values = {kind: set() for kind in ENTITIES}
    for order in record["expected"]["orders"]:
        for lead in order.get("leads", []):
            values["PERSON"].update(as_list(lead.get("name")))
            values["PHONE"].update(as_list(lead.get("phones")))
        values["PERSON"].update(as_list(order.get("agent_name")))
        values["PERSON"].update(as_list(order.get("celebrants")))
    return {
        kind: {v.strip() for v in group if isinstance(v, str) and v.strip()}
        for kind, group in values.items()
    }


def locate(text, kind, value):
    if kind == "PHONE":
        digits = re.sub(r"[^0-9]", "", value)
        if not digits:
            return set()
        # Equal digits only; do not normalize national prefixes for the RAW reference.
        patterns = [
            r"(?<![0-9])" + re.escape(value) + r"(?![0-9])",
            r"(?<![0-9])(?:\+"
            + HORIZONTAL
            + r"*)?\(?"
            + PHONE_SEPARATOR.join(digits)
            + r"\)?(?![0-9])",
        ]
    else:
        # Do not match the first name inside a longer word. Match case variants and
        # horizontal whitespace; never invent a different inflection of the name.
        parts = re.split(HORIZONTAL + "+", value)
        patterns = [
            r"(?<!\w)" + (HORIZONTAL + "+").join(map(re.escape, parts)) + r"(?!\w)"
        ]
    return {
        (kind, m.start(), m.end())
        for pattern in patterns
        for m in re.finditer(pattern, text, flags=re.IGNORECASE)
    }


def maximal_spans(spans):
    # The same occurrence can be annotated both as a first name and a full name.
    # Do not count the contained span twice.
    ordered = sorted(set(spans), key=lambda s: (s[0], s[1], -s[2]))
    result = []
    for span in ordered:
        kind, start, end = span
        if not any(k == kind and a <= start and end <= b for k, a, b in result):
            result.append(span)
    return set(result)


def known_reference(record):
    by_message = {m["id"]: set() for m in record["messages"]}
    unlocated = {kind: [] for kind in ENTITIES}
    for kind, values in annotation_values(record).items():
        for value in sorted(values):
            found = False
            # A repeated value must be masked wherever it occurs in this context,
            # not only in the message selected as the order's source.
            for message in record["messages"]:
                spans = locate(message["text"], kind, value)
                by_message[message["id"]].update(spans)
                found = found or bool(spans)
            if not found:
                unlocated[kind].append(value)
    return {mid: maximal_spans(spans) for mid, spans in by_message.items()}, unlocated


def decode_spans(original, masked, replacements):
    """Map actual emitted markers back to exact offsets in the original text.

    Never find predictions by running a second recognizer on the source text.
    Literal marker-shaped text in the source is preserved, not treated as PII.
    """
    spans = set()
    parts = []
    offset = 0
    previous = 0
    for match in MARKER_PATTERN.finditer(masked):
        prefix = masked[previous : match.start()]
        parts.append(prefix)
        offset += len(prefix)
        marker = match.group()
        value = replacements.get(marker, marker)
        if marker in replacements:
            kind = marker[1:].split("_", 1)[0]
            spans.add((kind, offset, offset + len(value)))
        parts.append(value)
        offset += len(value)
        previous = match.end()
    parts.append(masked[previous:])
    if "".join(parts) != original:
        raise ValueError("Метки не восстанавливают исходный текст")
    return spans


def overlap(a, b):
    return a[1] < b[2] and b[1] < a[2]


def masking_level(text, span, predictions):
    kind, start, end = span
    # Count meaningful characters: leaving a hyphen/space does not disclose a name
    # or digits. Exact-boundary metrics are reported separately.
    positions = [
        i
        for i in range(start, end)
        if (text[i].isdigit() if kind == "PHONE" else text[i].isalnum())
    ]
    if not positions:
        positions = list(range(start, end))
    count = sum(any(a <= i < b for _, a, b in predictions) for i in positions)
    return (
        "fully_masked"
        if count == len(positions)
        else "partially_masked" if count else "unmasked"
    )


def add_scores(counters, text, expected, predicted, *, complete=False):
    for kind in ENTITIES:
        gold = {s for s in expected if s[0] == kind}
        pred = {s for s in predicted if s[0] == kind}
        c = counters[kind]
        c["reference_spans"] += len(gold)
        c["predicted_spans"] += len(pred)
        c["exact_matches"] += len(gold & pred)
        for span in gold:
            c[masking_level(text, span, predicted)] += 1
        c["nonexact_overlapping_predictions"] += sum(
            s not in gold and any(overlap(s, g) for g in gold) for s in pred
        )
        c["predictions_without_known_overlap"] += sum(
            not any(overlap(s, g) for g in gold) for s in pred
        )
        if complete:
            c["tp"] += len(gold & pred)
            c["fp"] += len(pred - gold)
            c["fn"] += len(gold - pred)


def ratio(n, d):
    return n / d if d else None


def score_report(c, *, complete=False, enabled=True):
    keys = (
        "reference_spans",
        "predicted_spans",
        "exact_matches",
        "fully_masked",
        "partially_masked",
        "unmasked",
        "nonexact_overlapping_predictions",
        "predictions_without_known_overlap",
    )
    result = {key: c[key] for key in keys}
    result["enabled"] = enabled
    result["exact_recall"] = (
        ratio(c["exact_matches"], c["reference_spans"]) if enabled else None
    )
    result["full_mask_recall"] = (
        ratio(c["fully_masked"], c["reference_spans"]) if enabled else None
    )
    if complete:
        tp, fp, fn = (c[k] for k in ("tp", "fp", "fn"))
        result.update(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=ratio(tp, tp + fp) if enabled else None,
            recall=ratio(tp, tp + fn) if enabled else None,
            f1=ratio(2 * tp, 2 * tp + fp + fn) if enabled else None,
        )
    return result


def span_json(spans, text=None):
    result = []
    for kind, start, end in sorted(spans, key=lambda s: (s[1], s[2], s[0])):
        item = {"type": kind, "start": start, "end": end}
        if text is not None:
            item["value"] = text[start:end]
        result.append(item)
    return result


def parse_review_spans(items, text):
    if not isinstance(items, list):
        raise ValueError("entities должен быть массивом")
    result = set()
    for item in items:
        kind, start, end = item["type"], item["start"], item["end"]
        if (
            kind not in ENTITIES
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
        ):
            raise ValueError("Некорректная разметка проверенного сообщения")
        if "value" in item and item["value"] != text[start:end]:
            raise ValueError("value не соответствует границам проверенной сущности")
        span = (kind, start, end)
        if span in result or any(overlap(span, other) for other in result):
            raise ValueError("Пересекающиеся или повторяющиеся эталонные сущности")
        result.add(span)
    return result


def load_review(path, records):
    source = {
        (r["example_id"], m["id"]): m["text"] for r in records for m in r["messages"]
    }
    reviewed = {}
    with Path(path).open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("reviewed") is not True:
                continue
            key = (item["example_id"], item["message_id"])
            if key not in source or key in reviewed:
                raise ValueError(
                    f"Неизвестное или повторяющееся проверенное сообщение: {key}"
                )
            text = source[key]
            if (
                item.get("text_sha256") != text_hash(text)
                or item.get("text", text) != text
            ):
                raise ValueError(f"Текст проверенного сообщения изменился: {key}")
            reviewed[key] = parse_review_spans(item["entities"], text)
    if not reviewed:
        raise ValueError("Нет сообщений с reviewed=true")
    return reviewed


def select_records(records, dataset, limit, seed):
    rng = random.Random(seed)
    selected = []
    for kind in TYPES:
        if dataset != "all" and kind != dataset:
            continue
        group = [r for r in records if r["message_type"] == kind]
        selected.extend(
            rng.sample(group, limit) if limit and len(group) > limit else group
        )
    return selected


def evaluate(records, anonymizer, *, reviewed=None, collect_review=False):
    reviewed = reviewed or {}
    enabled = {
        "PHONE": anonymizer.anonymize_phones,
        "PERSON": anonymizer.anonymize_persons,
    }
    known = defaultdict(lambda: defaultdict(Counter))
    complete = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    times = defaultdict(list)
    issues = []
    review_rows = []
    for record in records:
        example_id = record["example_id"]
        kind = record["message_type"]
        groups = ("all", kind)
        source = {m["id"]: m["text"] for m in record["messages"]}
        expected, unlocated = known_reference(record)
        for group in groups:
            t = totals[group]
            t["examples"] += 1
            t["messages"] += len(source)
            for entity in ENTITIES:
                t[f"unlocated_{entity.lower()}_values"] += len(unlocated[entity])
            t["reviewed_messages_selected"] += sum(
                (example_id, mid) in reviewed for mid in source
            )
        if any(unlocated.values()):
            issues.append(
                {
                    "example_id": example_id,
                    "unlocated_reference_values": {
                        k: len(v) for k, v in unlocated.items()
                    },
                }
            )
        start = perf_counter()
        try:
            masked, replacements = anonymize_group(source, anonymizer.anonymize)
            elapsed = perf_counter() - start
            if set(masked) != set(source):
                raise ValueError("Список сообщений изменился при обезличивании")
            predicted = {
                mid: decode_spans(text, masked[mid], replacements)
                for mid, text in source.items()
            }
        except Exception as exc:
            for group in groups:
                totals[group]["execution_errors"] += 1
                totals[group]["failed_messages"] += len(source)
            issues.append({"example_id": example_id, "error_type": type(exc).__name__})
            continue
        for group in groups:
            times[group].append(elapsed)
            totals[group]["successful_examples"] += 1
            totals[group]["successful_messages"] += len(source)
        for mid, text in source.items():
            pred = predicted[mid]
            gold = expected[mid]
            key = (example_id, mid)
            try:
                restored = restore_text(masked[mid], replacements) == text
            except ValueError:
                restored = False
            for group in groups:
                totals[group]["restored_messages"] += restored
                totals[group]["restoration_errors"] += not restored
                add_scores(known[group], text, gold, pred)
                if key in reviewed:
                    totals[group]["reviewed_messages_scored"] += 1
                    add_scores(
                        complete[group], text, reviewed[key], pred, complete=True
                    )
            missed = {s for s in gold if masking_level(text, s, pred) != "fully_masked"}
            extra = {
                s for s in pred if not any(g[0] == s[0] and overlap(s, g) for g in gold)
            }
            if missed or extra or not restored:
                issues.append(
                    {
                        "example_id": example_id,
                        "message_id": mid,
                        "not_fully_masked": span_json(missed),
                        "unverified_predictions": span_json(extra),
                        "restoration_ok": restored,
                    }
                )
            if collect_review:
                review_rows.append(
                    {
                        "example_id": example_id,
                        "message_id": mid,
                        "message_type": kind,
                        "text_sha256": text_hash(text),
                        "text": text,
                        "reviewed": key in reviewed,
                        "entities": span_json(reviewed.get(key, gold), text),
                        "predicted_entities": span_json(pred, text),
                        "anonymized_text": masked[mid],
                        "restoration_ok": restored,
                        "unlocated_reference_values": (
                            unlocated if mid == next(iter(source)) else {}
                        ),
                    }
                )
    groups_report = {}
    for group, t in totals.items():
        elapsed = times[group]
        groups_report[group] = {
            "counts": {
                **dict(t),
                "execution_errors": t["execution_errors"],
                "restoration_errors": t["restoration_errors"],
            },
            "restoration_rate": ratio(t["restored_messages"], t["successful_messages"]),
            "seconds": sum(elapsed),
            "mean_seconds_per_example": ratio(sum(elapsed), len(elapsed)),
            "median_seconds_per_example": median(elapsed) if elapsed else None,
            "partial_order_reference": {
                k: score_report(known[group][k], enabled=enabled[k]) for k in ENTITIES
            },
            "reviewed_complete_reference": (
                {
                    k: score_report(
                        complete[group][k], complete=True, enabled=enabled[k]
                    )
                    for k in ENTITIES
                }
                if t["reviewed_messages_scored"]
                else None
            ),
        }
    return {"groups": groups_report, "issues": issues}, review_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--dataset", choices=(*TYPES, "all"), default="all")
    parser.add_argument(
        "--limit", type=int, default=0, help="Случайная выборка на каждый тип; 0 = все"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--phones",
        action=argparse.BooleanOptionalAction,
        default=config.ANONYMIZE_PHONES,
    )
    parser.add_argument(
        "--persons",
        action=argparse.BooleanOptionalAction,
        default=config.ANONYMIZE_PERSONS,
    )
    parser.add_argument(
        "--person-engine", choices=("spacy", "natasha"), default=config.PERSON_ENGINE
    )
    parser.add_argument("--person-model", default=config.PERSON_MODEL_NAME)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--review-output",
        type=Path,
        help="Локальный JSONL с исходными текстами для ручной проверки",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="JSONL с полностью проверенными сообщениями (reviewed=true)",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit должен быть >= 0")
    if not args.phones and not args.persons:
        parser.error("Включите хотя бы один вид обезличивания")
    inputs = {args.input.resolve()}
    if args.reference:
        inputs.add(args.reference.resolve())
    outputs = [args.output.resolve()] + (
        [args.review_output.resolve()] if args.review_output else []
    )
    if set(outputs) & inputs or len(set(outputs)) != len(outputs):
        parser.error("Файлы отчета, разметки и исходных данных должны различаться")
    records = read_jsonl(args.input)
    reviewed = load_review(args.reference, records) if args.reference else None
    selected = select_records(records, args.dataset, args.limit, args.seed)
    if not selected:
        parser.error("Нет примеров для выбранного датасета")
    if reviewed and not any(
        (r["example_id"], m["id"]) in reviewed for r in selected for m in r["messages"]
    ):
        parser.error("Выборка не содержит проверенных сообщений")
    anonymizer = MessageAnonymizer(
        anonymize_phones=args.phones,
        anonymize_persons=args.persons,
        phone_region=config.PHONE_DEFAULT_REGION,
        phone_leniency=config.PHONE_LENIENCY,
        person_engine=args.person_engine,
        person_model=args.person_model,
    )
    # Fail early on missing local packages/models instead of scoring thousands of
    # failures.
    start = perf_counter()
    anonymizer.anonymize("Иван Иванов. Телефон: +7 900 000-00-00.")
    startup_seconds = perf_counter() - start
    report, review_rows = evaluate(
        selected, anonymizer, reviewed=reviewed, collect_review=bool(args.review_output)
    )
    report["settings"] = {
        "input": str(args.input),
        "dataset": args.dataset,
        "limit_per_type": args.limit,
        "seed": args.seed,
        "anonymize_phones": args.phones,
        "anonymize_persons": args.persons,
        "phone_region": config.PHONE_DEFAULT_REGION,
        "phone_leniency": config.PHONE_LENIENCY,
        "person_engine": args.person_engine,
        "person_model": args.person_model,
        "warmup_seconds": startup_seconds,
    }
    report["reference_note"] = (
        "Разметка заказов неполная для ПДн; exact_recall и full_mask_recall относятся "
        "только к "
        "найденным в тексте размеченным сущностям. Неизвестные предсказания не "
        "являются FP. "
        "Precision/F1 доступны только на полностью проверенных сообщениях. "
        "Ошибки выполнения учитываются отдельно; метрики рассчитаны на успешно "
        "обработанных сообщениях."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.review_output:
        write_jsonl(args.review_output, review_rows)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "issues"},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Отчет: {args.output}")
    if args.review_output:
        print(
            f"Разметка для ручной проверки (содержит исходные ПДн): "
            f"{args.review_output}"
        )
    if (
        report["groups"]["all"]["counts"]["execution_errors"]
        or report["groups"]["all"]["counts"]["restoration_errors"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
