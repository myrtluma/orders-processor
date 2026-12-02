"""Local feedback, drift, dataset versions and explicit deployment approvals."""

import argparse
import json
from pathlib import Path

from app.config import DATABASE_PATH
from app.mlops.feedback import FeedbackStore, feedback_path, reviewed_metrics, digest
from app.mlops.lifecycle import Lifecycle, settings
from app.mlops.drift import baseline_from_details
from app.mlops.retraining import prepare_retraining, colab_archive
from app.mlops.versions import (
    ROOT,
    KINDS,
    ACTIVE_MODELS,
    MODEL_REGISTRY,
    HISTORY,
    read_json,
    write_json,
    register_model,
    approve_model,
    rollback,
)
from scripts.split_datasets import read

TYPES = ("standard_template", *KINDS)
BASE_SPLITS = ROOT / "results/dataset_preparation/splits"


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def save_quality(store, output):
    reports = []
    for identity in store.identities():
        rows = store.latest(version=identity["version"], reviewed=True)
        if not rows:
            continue
        m = reviewed_metrics(rows)
        kind = identity["kind"]
        metrics = {
            stage: {"all": result, kind: result}
            for stage, result in m.items()
            if result["counts"].get("total")
        }
        key = digest([(r["id"], r["reviewed_at"]) for r in rows])
        summary = {
            "examples": len(rows),
            "execution_errors": 0,
            "rejected_orders": sum(r["rejected"] for r in rows),
            "normalized_reference_status": ["reviewed"],
            "metrics": metrics,
            "selection": {
                kind: {
                    "extractor": identity["extractor"],
                    "mode": identity["mode"],
                    "identity": identity,
                }
            },
            "evaluation": {
                "split": "reviewed_live",
                "complete": False,
                "sample_sha256": key,
            },
            "sample_note": "Human-selected successful extraction contexts; not a "
            "random sample of all traffic",
        }
        path = (
            Path(output) / kind / identity["version"][:16] / key[:16] / "summary.json"
        )
        if not path.exists():
            write_json(path, summary)
        reports.append(
            {
                "path": str(path),
                "examples": len(rows),
                "f1": m["normalized"]["entity_micro"]["f1"],
            }
        )
    return reports


def update_baseline(input_path, summary_path, output):
    summary = read_json(summary_path)
    selections = summary["selection"]
    if len(selections) != 1:
        raise ValueError("Нужен отчет для одного типа сообщений")
    kind, selection = next(iter(selections.items()))
    if (summary.get("evaluation") or {}).get("split") == "test" or Path(
        input_path
    ).parent.name == "test":
        raise ValueError("Test не используется для настройки мониторинга")
    details_path = Path(summary_path).with_name("details.jsonl")
    with details_path.open(encoding="utf-8-sig") as f:
        details = [json.loads(line) for line in f if line.strip()]
    identity = selection.get("identity") or {}
    if identity:
        from app.mlops.versions import file_hash

        if (summary.get("evaluation") or {}).get("raw_sha256") != file_hash(input_path):
            raise ValueError("Хеш входной выборки не совпадает с отчетом")
    base = baseline_from_details(
        read(Path(input_path)),
        details,
        kind=kind,
        extractor=selection["extractor"],
        mode=selection["mode"],
        version=identity.get("version"),
    )
    # Use final predictions (the same stage as runtime metrics).
    base["entity_f1"] = summary["metrics"]["normalized"][kind]["entity_micro"]["f1"]
    base["split"] = (summary.get("evaluation") or {}).get("split", "unspecified")
    old = read_json(output, {"schema_version": 1, "baselines": []})
    keys = ("kind", "extractor", "mode", "model", "prompt_name", "version")
    old["baselines"] = [
        b for b in old["baselines"] if any(b.get(k) != base.get(k) for k in keys)
    ] + [base]
    write_json(output, old)
    return {
        "kind": kind,
        "extractor": base["extractor"],
        "mode": base["mode"],
        "examples": base["examples"],
        "version": base["version"],
        "path": str(output),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database",
        type=Path,
        default=DATABASE_PATH,
        help="Business database used only to derive default feedback path",
    )
    p.add_argument(
        "--lifecycle-db",
        type=Path,
        help="Same local SQLite file as main.py --lifecycle-db",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "status", help="Aggregate drift, reviewed quality and retraining recommendation"
    )
    export = sub.add_parser("export-review")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--dataset", choices=TYPES)
    export.add_argument("--limit", type=int, default=20)
    imp = sub.add_parser("import-review")
    imp.add_argument("--input", type=Path, required=True)
    imp.add_argument("--reviewer", required=True)
    q = sub.add_parser(
        "quality", help="Save aggregate human-reviewed metrics for MLflow"
    )
    q.add_argument("--output", type=Path, default=ROOT / "results/feedback")
    retrain = sub.add_parser("prepare-retraining")
    retrain.add_argument("--source", type=Path, default=BASE_SPLITS)
    retrain.add_argument("--output", type=Path, required=True)
    retrain.add_argument(
        "--minimum", type=int, help="Override the minimum new reviewed examples"
    )
    archive = sub.add_parser("colab-archive")
    archive.add_argument("--source", type=Path, required=True)
    archive.add_argument("--output", type=Path, required=True)
    archive.add_argument(
        "--synthetic-only",
        action="store_true",
        help=(
            "Human confirms all exported texts and labels are safe "
            "synthetic/deidentified data"
        ),
    )
    baseline = sub.add_parser(
        "baseline",
        help=(
            "Rebuild a reference from matching existing model evaluation, without "
            "inference"
        ),
    )
    baseline.add_argument("--input", type=Path, required=True)
    baseline.add_argument("--summary", type=Path, required=True)
    baseline.add_argument(
        "--output", type=Path, default=ROOT / "configs/drift_baselines.json"
    )
    register = sub.add_parser("register-model")
    register.add_argument("--model-path", type=Path, required=True)
    sub.add_parser("versions")
    approve = sub.add_parser("approve-model")
    approve.add_argument("--dataset", choices=KINDS, required=True)
    approve.add_argument("--model-path", type=Path, required=True)
    approve.add_argument("--candidate-report", type=Path, required=True)
    approve.add_argument("--incumbent-report", type=Path, required=True)
    approve.add_argument("--allow-provisional-reference", action="store_true")
    undo = sub.add_parser("rollback")
    undo.add_argument("--dataset", choices=KINDS, required=True)
    undo.add_argument("--artifact", choices=("model", "prompt"), required=True)
    args = p.parse_args()
    if args.command == "register-model":
        print_json(register_model(args.model_path))
        return
    if args.command == "versions":
        from app.optimization.registry import ACTIVE

        print_json(
            {
                "registered_models": [
                    read_json(f) for f in sorted(MODEL_REGISTRY.glob("*.json"))
                ],
                "active_models": read_json(ACTIVE_MODELS, {}),
                "active_prompts": read_json(ACTIVE, {}),
                "history": read_json(HISTORY, []),
            }
        )
        return
    if args.command == "approve-model":
        print_json(
            approve_model(
                args.model_path,
                args.dataset,
                args.candidate_report,
                args.incumbent_report,
                allow_provisional=args.allow_provisional_reference,
            )
        )
        print(
            "Версия GLiNER выбрана. Маршрутизация pipelines.yaml не изменена; для "
            "применения перезапустите приложение."
        )
        return
    if args.command == "rollback":
        from app.optimization.registry import ACTIVE

        print_json(
            rollback(
                ACTIVE_MODELS if args.artifact == "model" else ACTIVE, args.dataset
            )
        )
        print("Перезапустите приложение.")
        return
    if args.command == "baseline":
        print_json(update_baseline(args.input, args.summary, args.output))
        return
    if args.command == "colab-archive":
        print(
            colab_archive(args.source, args.output, synthetic_only=args.synthetic_only)
        )
        return
    path = args.lifecycle_db or feedback_path(args.database)
    if args.command == "status":
        lifecycle = Lifecycle(path)
        print_json(
            {
                "database": str(path),
                "versions": lifecycle.report(),
                "note": "Drift is a signal, not actual quality. Reviews are selected, "
                "not necessarily representative.",
            }
        )
        return
    store = FeedbackStore(path)
    if args.command == "export-review":
        if args.limit < 1:
            p.error("--limit должен быть положительным")
        if args.output.exists():
            p.error("Файл уже существует; выберите другое имя")
        items = store.export_review(kind=args.dataset, limit=args.limit)
        write_json(args.output, items)
        print(
            f"Экспортировано {len(items)} примеров для локальной ручной проверки: "
            f"{args.output}"
        )
    elif args.command == "import-review":
        print(
            f"Добавлено проверенных записей: "
            f"{store.import_review(read_json(args.input), args.reviewer)}"
        )
    elif args.command == "quality":
        print_json(save_quality(store, args.output))
    elif args.command == "prepare-retraining":
        minimum = (
            args.minimum
            if args.minimum is not None
            else settings()["feedback"]["minimum_training_examples"]
        )
        print_json(prepare_retraining(store, args.source, args.output, minimum=minimum))
        print(
            "Новый Train готов. Validation и Test сохранены. Перед внешней передачей "
            "нужна ручная проверка персональных данных."
        )


if __name__ == "__main__":
    main()
