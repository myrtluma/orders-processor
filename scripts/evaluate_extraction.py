"""Evaluate the real extraction pipeline on a dataset without registration or MAX."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from datetime import datetime
from copy import deepcopy

from app.configuration import ConfigurationLoader
from scripts.prepare_normalized import DEFAULT_RAW, read_jsonl, fingerprint

TYPES = ("standard_template", "nonstandard_template", "free_form")
FIELDS = (
    "event_type",
    "event_date",
    "event_time",
    "region",
    "city",
    "guest_count",
    "agent_id",
    "agent_name",
    "celebrants",
    "occasion_date",
    "order_tags",
)


def values(order):
    result = {}
    for key in FIELDS:
        val = order.get(key)
        result[key] = Counter(
            val if isinstance(val, list) else [] if val is None else [val]
        )
    leads = order.get("leads", [])
    result["lead_name"] = Counter(lead["name"] for lead in leads if lead.get("name"))
    result["lead_phone"] = Counter(p for lead in leads for p in lead["phones"])
    # Full contact objects preserve multi-phone grouping, including unnamed leads.
    result["lead_links"] = Counter(
        (lead.get("name"), tuple(sorted(lead["phones"]))) for lead in leads
    )
    result["source_message_ids"] = Counter(order.get("source_message_ids", []))
    return result


def align(expected, predicted):
    # One-to-one greedy matching, prioritizing shared source IDs, then exact
    # entity overlap. Never align orders with disjoint source IDs.
    candidates = []
    for i, e in enumerate(expected):
        a = values(e)
        for j, p in enumerate(predicted):
            b = values(p)
            shared = sum((a["source_message_ids"] & b["source_message_ids"]).values())
            if shared:
                overlap = sum(
                    sum((a[k] & b[k]).values())
                    for k in a
                    if k not in ("source_message_ids", "lead_links")
                )
                exact = a["source_message_ids"] == b["source_message_ids"]
                candidates.append((exact, shared, overlap, -i, -j))
    used_e, used_p, pairs = set(), set(), []
    for _, _, _, ni, nj in sorted(candidates, reverse=True):
        i, j = -ni, -nj
        if i not in used_e and j not in used_p:
            pairs.append((expected[i], predicted[j]))
            used_e.add(i)
            used_p.add(j)
    return (
        pairs
        + [(e, {}) for i, e in enumerate(expected) if i not in used_e]
        + [({}, p) for j, p in enumerate(predicted) if j not in used_p]
    )


def score_counts(c):
    tp, fp, fn = (c[k] for k in ("tp", "fp", "fn"))
    return {
        **dict(c),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


class Metrics:
    def __init__(self):
        self.fields = defaultdict(Counter)
        self.examples = Counter()
        self.detection = Counter()

    def add(self, expected, predicted, *, failed=False):
        self.examples["total"] += 1
        self.examples["errors"] += failed
        self.examples["expected_orders"] += len(expected)
        self.examples["predicted_orders"] += len(predicted)
        self.examples["order_count_correct"] += not failed and len(expected) == len(
            predicted
        )
        if expected:
            self.detection["tp" if predicted else "fn"] += 1
        elif predicted:
            self.detection["fp"] += 1
        elif not failed:
            self.detection["tn"] += 1
        else:
            self.detection["negative_execution_errors"] += 1
        pairs = align(expected, predicted)
        exact = not failed and len(expected) == len(predicted)
        for e, p in pairs:
            a, b = values(e), values(p)
            matched = bool(e and p)
            self.examples["matched_orders"] += matched
            equal = matched and a == b and e.get("comment") == p.get("comment")
            self.examples["exact_orders"] += equal
            exact = exact and equal
            self.examples["exact_comments"] += matched and e.get("comment") == p.get(
                "comment"
            )
            for k in a:
                self.fields[k]["tp"] += sum((a[k] & b[k]).values())
                self.fields[k]["fp"] += sum((b[k] - a[k]).values())
                self.fields[k]["fn"] += sum((a[k] - b[k]).values())
        self.examples["exact_examples"] += exact

    def report(self):
        micro = Counter()
        for k, c in self.fields.items():
            if k not in ("lead_links", "source_message_ids"):
                micro.update(c)
        return {
            "counts": dict(self.examples),
            "order_count_accuracy": (
                self.examples["order_count_correct"] / self.examples["total"]
                if self.examples["total"]
                else None
            ),
            "exact_example_rate": (
                self.examples["exact_examples"] / self.examples["total"]
                if self.examples["total"]
                else None
            ),
            "detection": score_counts(self.detection),
            "entity_micro": score_counts(micro),
            "fields": {k: score_counts(c) for k, c in self.fields.items()},
        }


def load_reference(raw, path):
    reference = {r["example_id"]: r for r in read_jsonl(path)}
    if set(reference) != {r["example_id"] for r in raw} or any(
        reference[r["example_id"]].get("raw_sha256") != fingerprint(r) for r in raw
    ):
        raise ValueError(
            "Normalized не соответствует текущему Raw. Пересоздайте эталон и проверьте "
            "его."
        )
    return reference


def evaluate(records, pipelines, reference=None):
    metrics = defaultdict(Metrics)
    details = []
    usage, times = Counter(), []
    cost, cost_known, cost_missing = 0.0, 0, 0
    for record in records:
        kind = record["message_type"]
        pipeline = pipelines[kind]
        start = perf_counter()
        metadata, raw_pred, normalized_pred, error = {}, [], [], None
        extracted_snapshot = None
        try:
            result = pipeline.extract_group(
                deepcopy(record["messages"]), capture_extracted=True
            )
            metadata = result["metadata"]
            extracted_snapshot = result["extracted_orders"]
            raw_pred = extracted_snapshot if pipeline.output_mode == "raw" else []
            normalized_pred = result["orders"]
        except Exception as exc:
            # Count failures, including failed negatives, never as correct empty
            # results.
            metadata = getattr(exc, "metadata", {}) or {}
            extracted_snapshot = getattr(exc, "extracted_orders", None)
            raw_pred = (
                (extracted_snapshot or [])
                if pipeline.output_mode == "raw"
                and getattr(exc, "input_validated", True)
                else []
            )
            error = {"type": type(exc).__name__, "message": str(exc)}
        elapsed = perf_counter() - start
        times.append(elapsed)
        usage.update(metadata.get("usage") or {})
        if metadata.get("estimated_cost_rub") is not None:
            cost += metadata["estimated_cost_rub"]
            cost_known += 1
        elif metadata.get("provider") != "python":
            cost_missing += 1
        for stage, expected, predicted in (
            ("raw", record["expected"]["orders"], raw_pred),
            (
                "normalized",
                (
                    reference[record["example_id"]]["expected"]["orders"]
                    if reference is not None
                    else []
                ),
                normalized_pred,
            ),
        ):
            if (
                stage == "raw"
                and pipeline.output_mode != "raw"
                or stage == "normalized"
                and reference is None
            ):
                continue
            for group in ("all", kind):
                metrics[(stage, group)].add(
                    expected,
                    predicted,
                    failed=error is not None
                    and not (
                        stage == "raw"
                        and metadata.get("failure_stage") == "postprocessing"
                    ),
                )
        details.append(
            {
                "example_id": record["example_id"],
                "message_type": kind,
                "seconds": elapsed,
                "output_mode": pipeline.output_mode,
                "error": error,
                "metadata": metadata,
                "extracted_orders": extracted_snapshot,
                "raw_predicted": raw_pred if pipeline.output_mode == "raw" else None,
                "normalized_predicted": normalized_pred,
                "raw_expected": record["expected"]["orders"],
                "normalized_expected": (
                    reference[record["example_id"]]["expected"]["orders"]
                    if reference is not None
                    else None
                ),
            }
        )
    summary = {
        "examples": len(records),
        "execution_errors": sum(d["error"] is not None for d in details),
        "rejected_orders": sum(
            len(d["metadata"].get("rejected_orders", [])) for d in details
        ),
        "repaired_fields": sum(
            len(d["metadata"].get("repaired_fields", [])) for d in details
        ),
        "seconds": sum(times),
        "mean_seconds": sum(times) / len(times) if times else None,
        "usage": dict(usage),
        "estimated_cost_rub": cost if cost_known else None,
        "cost_known_examples": cost_known,
        "cost_unknown_examples": cost_missing,
        "normalized_reference_status": (
            sorted({r.get("reference_status", "unknown") for r in reference.values()})
            if reference is not None
            else None
        ),
        "metrics": {
            stage: {
                group: m.report() for (s, group), m in metrics.items() if s == stage
            }
            for stage in ("raw", "normalized")
        },
    }
    return summary, details


def main():
    from app.extraction.component_setup import create_configured_extractor
    from app.mlops.versions import describe_pipeline, file_hash
    from app.mlops.retraining import verified_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=(*TYPES, "all"), default="standard_template"
    )
    parser.add_argument(
        "--extractor",
        default=None,
        help="Имя компонента из components.yaml; по умолчанию рабочая маршрутизация",
    )
    parser.add_argument("--mode", choices=("raw", "normalized"), default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Количество примеров на каждый тип; 0 = все",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW)
    parser.add_argument(
        "--normalized",
        type=Path,
        default=None,
        help="Путь к нормализованному эталону; без него метрики только Raw",
    )
    parser.add_argument(
        "--allow-api", action="store_true", help="Явное разрешение внешних API-запросов"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Проверить другую локальную версию GLiNER без изменения конфигурации",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "validation_pilot", "test"),
        help="Подтвердить полный split по manifest; для Test обязательно",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit должен быть >= 0")
    all_records = read_jsonl(args.input)
    records, counts = [], Counter()
    for r in all_records:
        kind = r["message_type"]
        if (
            args.dataset not in ("all", kind)
            or args.limit
            and counts[kind] >= args.limit
        ):
            continue
        records.append(r)
        counts[kind] += 1
    if not records:
        parser.error("Нет примеров для теста")
    config = ConfigurationLoader()
    selection = {}
    for kind in counts:
        name = args.extractor or config.get_pipeline(kind)["processing"]["extractor"]
        settings = config.get_component("extractors", name)
        mode = args.mode or settings.get("output_mode", "normalized")
        if settings["execution"] == "external" and not args.allow_api:
            parser.error("Для внешнего API необходимо явно указать --allow-api")
        if mode == "normalized" and args.normalized is None:
            parser.error("Для normalized укажите --normalized путь к эталону")
        if settings["type"] == "python" and (
            mode != "raw" or kind != "standard_template"
        ):
            parser.error(
                "Текущий Python-экстрактор поддерживает только стандартные шаблоны в "
                "raw"
            )
        if args.mode is None and settings["type"] == "gigachat":
            from app.optimization.registry import ACTIVE

            if ACTIVE.exists():
                active = json.loads(ACTIVE.read_text(encoding="utf-8")).get(kind)
                if active:
                    mode = active["mode"]
        if mode == "normalized" and args.normalized is None:
            parser.error("Для normalized укажите --normalized путь к эталону")
        selection[kind] = {"extractor": name, "mode": mode}
    reference = (
        load_reference(all_records, args.normalized) if args.normalized else None
    )
    if args.input.parent.name == "test" and args.split != "test":
        parser.error("Для независимого Test явно укажите --split test")
    evidence = {
        "split": "unspecified",
        "complete": False,
        "raw_sha256": file_hash(args.input),
        "normalized_sha256": file_hash(args.normalized) if args.normalized else None,
    }
    split = args.split
    if (
        split is None
        and args.normalized
        and args.input.parent.name in ("train", "validation", "validation_pilot")
        and args.limit == 0
        and len(counts) == 1
    ):
        if (args.input.parent.parent / "manifest.json").is_file():
            split = args.input.parent.name
    if split is not None:
        if len(counts) != 1 or args.normalized is None or args.limit != 0:
            parser.error(
                "Для полного split укажите один тип, --limit 0 и нормализованный эталон"
            )
        evidence = verified_split(
            args.input, args.normalized, next(iter(counts)), split, records
        )
    pipelines = {
        kind: create_configured_extractor(
            kind,
            extractor_name=s["extractor"],
            output_mode=s["mode"],
            capture_raw_response=True,
            model_path=args.model_path,
        )
        for kind, s in selection.items()
    }
    for kind, pipeline in pipelines.items():
        selection[kind]["identity"] = describe_pipeline(
            kind, selection[kind]["extractor"], pipeline
        )
    summary, details = evaluate(records, pipelines, reference)
    summary["selection"] = selection
    summary["evaluation"] = evidence
    path = (
        DEFAULT_RAW.parents[1]
        / "evaluation"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    path.mkdir(parents=True, exist_ok=False)
    (path / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (path / "details.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Результаты: {path}")


if __name__ == "__main__":
    main()
