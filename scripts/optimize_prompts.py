"""Offline prompt optimization; does not register orders or write to MAX/DB."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import random
from time import perf_counter
from datetime import datetime
import traceback
import yaml

from app.optimization.registry import ROOT, ACTIVE, digest, write_json, load_artifact
from app.extraction.component_setup import create_configured_extractor
from scripts.evaluate_extraction import evaluate, load_reference
from scripts.prepare_normalized import read_jsonl, write_jsonl

SPLITS = ROOT / "results/dataset_preparation/splits"
OUTPUT = ROOT / "results/optimization"
KINDS = ("nonstandard_template", "free_form")
MODES = ("raw", "normalized")
OPTIMIZERS = ("gepa", "miprov2", "simba")


def load_split(root, kind, split):
    folder = root / kind / split
    raw = read_jsonl(folder / "orders_raw.jsonl")
    if not raw or any(r["message_type"] != kind for r in raw):
        raise ValueError(f"Пустая или смешанная выборка: {folder}")
    ref = load_reference(raw, folder / "orders_normalized.jsonl")
    manifest = json.loads((root / kind / "manifest.json").read_text(encoding="utf-8"))
    if [r["example_id"] for r in raw] != manifest["splits"][split]["example_ids"]:
        raise ValueError(f"Состав выборки отличается от manifest: {folder}")
    hashes = {
        p.name: digest(p.read_text(encoding="utf-8-sig"))
        for p in (folder / "orders_raw.jsonl", folder / "orders_normalized.jsonl")
    }
    return raw, ref, hashes


def pipeline(kind, mode):
    return create_configured_extractor(
        kind,
        extractor_name="gigachat",
        output_mode=mode,
        capture_raw_response=True,
        use_approved_prompt=False,
    )


def run_one(args, config, kind, mode, name):
    import dspy
    import numpy as np
    from app.optimization.adapter import (
        Budget,
        BudgetExhausted,
        CountedProvider,
        ReflectionLM,
        OrderAdapter,
        program,
        examples,
    )
    from app.optimization.optimizers import compile_program

    train, train_ref, train_hashes = load_split(args.splits, kind, "train")
    validation, val_ref, val_hashes = load_split(args.splits, kind, "validation_pilot")
    if {r["example_id"] for r in train} & {r["example_id"] for r in validation}:
        raise ValueError("Пересечение Train и Validation Pilot")
    pipe = pipeline(kind, mode)
    base = pipe.extractor.prompt
    settings = {
        "dataset": kind,
        "mode": mode,
        "optimizer": name,
        "seed": config["seed"],
        "config": config,
        "train_sha256": train_hashes,
        "validation_sha256": val_hashes,
        "base_sha256": digest(base),
        "model": pipe.extractor.provider.model,
        "dspy_version": dspy.__version__,
        "code_sha256": {
            str(p.relative_to(ROOT)): digest(p.read_text(encoding="utf-8"))
            for p in sorted((ROOT / "app/optimization").glob("*.py")) + [Path(__file__)]
        },
    }
    key = digest(json.dumps(settings, sort_keys=True))[:16]
    folder = args.output / kind / mode / name / key
    completed = folder / "summary.json"
    if completed.exists():
        print(f"SKIP completed: {kind}/{mode}/{name}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    attempt.mkdir()
    write_json(attempt / "settings.json", settings)
    maximum = config["max_api_calls"]
    reserve = 2 * len(validation)
    if maximum <= reserve:
        raise ValueError("Бюджет должен покрывать финальную оценку")
    budget = Budget(maximum - reserve)
    provider = pipe.extractor.provider
    pipe.extractor.provider = CountedProvider(provider, budget)
    adapter = OrderAdapter(pipe, kind)
    lm = ReflectionLM(provider, budget)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    started = perf_counter()
    print(
        f"START {kind}/{mode}/{name}: {len(train)} train, {len(validation)} "
        f"validation, budget={maximum}",
        flush=True,
    )
    try:
        student = program(adapter.original)
        with dspy.context(lm=lm, adapter=adapter):
            optimized = compile_program(
                name,
                student,
                examples(train, train_ref, mode),
                examples(validation, val_ref, mode),
                lm,
                config,
            )
        predictor = (
            optimized
            if isinstance(optimized, dspy.Predict)
            else optimized.predictors()[0]
        )
        optimized_prompt = adapter.render(predictor.signature, predictor.demos)
        artifact = {
            **settings,
            "prompt": optimized_prompt,
            "prompt_sha256": digest(optimized_prompt),
            "instructions": predictor.signature.instructions,
            "demo_count": len(predictor.demos),
        }
        write_json(attempt / "artifact.json", artifact)
        optimization_time = perf_counter() - started
        optimization_budget = budget.report()
        budget.maximum = maximum
        pipe.extractor.prompt = optimized_prompt
        summary, details = evaluate(validation, {kind: pipe}, val_ref)
        write_jsonl(attempt / "details.jsonl", details)
        summary.update(
            {
                "settings": settings,
                "optimization_seconds": optimization_time,
                "optimization_budget": optimization_budget,
                "total_budget": budget.report(),
                "artifact": str((attempt / "artifact.json").resolve()),
                "status": "complete",
            }
        )
        write_json(attempt / "summary.json", summary)
        write_json(completed, summary)
        print(
            f"DONE {kind}/{mode}/{name}: "
            f"F1={summary['metrics']['normalized']['all']['entity_micro']['f1']}",
            flush=True,
        )
    except (Exception, BudgetExhausted) as exc:
        write_json(
            attempt / "failure.json",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                "budget": budget.report(),
            },
        )
        print(f"FAILED {kind}/{mode}/{name}: {exc}", flush=True)
        if args.fail_fast:
            raise
    finally:
        pipe.extractor.prompt = base


def comparison(output):
    rows = []
    for path in sorted(output.glob("*/*/*/*/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        settings = s["settings"]
        m = s["metrics"]["normalized"]["all"]
        rows.append(
            {
                "dataset": settings["dataset"],
                "mode": settings["mode"],
                "optimizer": settings["optimizer"],
                "f1": m["entity_micro"]["f1"],
                "precision": m["entity_micro"]["precision"],
                "recall": m["entity_micro"]["recall"],
                "order_count_accuracy": m["order_count_accuracy"],
                "exact_order_rate": m["counts"].get("exact_orders", 0)
                / max(1, m["counts"]["expected_orders"]),
                "lead_links_f1": m["fields"]["lead_links"]["f1"],
                "errors": s["execution_errors"],
                "optimization_seconds": s["optimization_seconds"],
                "api_calls": s["total_budget"]["total_calls"],
                "tokens": s["total_budget"]["usage"].get("total_tokens"),
                "inference_seconds": s["mean_seconds"],
                "artifact": s["artifact"],
            }
        )
    if rows:
        output.mkdir(parents=True, exist_ok=True)
        with (output / "comparison.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def test_artifact(args):
    from app.optimization.adapter import Budget, CountedProvider

    path = args.test_artifact.resolve()
    artifact = json.loads(path.read_text(encoding="utf-8"))
    kind, mode = artifact["dataset"], artifact["mode"]
    pipe = pipeline(kind, mode)
    load_artifact(path, pipe.extractor, kind, mode)
    records, ref, hashes = load_split(args.splits, kind, "test")
    # Refuse repeat test by default: test must not become a tuning set.
    out = path.parent / "test_summary.json"
    if out.exists():
        raise ValueError("Этот артефакт уже проверен на Test")
    pipe.extractor.prompt = artifact["prompt"]
    pipe.extractor.prompt_name += ":" + artifact["prompt_sha256"][:12]
    from app.mlops.versions import describe_pipeline, file_hash

    identity = describe_pipeline(kind, "gigachat", pipe)
    budget = Budget(2 * len(records))
    pipe.extractor.provider = CountedProvider(pipe.extractor.provider, budget)
    summary, details = evaluate(records, {kind: pipe}, ref)
    folder = args.splits / kind / "test"
    summary.update(
        {
            "prompt_sha256": artifact["prompt_sha256"],
            "test_sha256": hashes,
            "budget": budget.report(),
            "selection": {
                kind: {"extractor": "gigachat", "mode": mode, "identity": identity}
            },
            "evaluation": {
                "split": "test",
                "complete": True,
                "raw_sha256": file_hash(folder / "orders_raw.jsonl"),
                "normalized_sha256": file_hash(folder / "orders_normalized.jsonl"),
            },
        }
    )
    write_jsonl(path.parent / "test_details.jsonl", details)
    write_json(out, summary)
    print(
        json.dumps(
            summary["metrics"]["normalized"]["all"], ensure_ascii=False, indent=2
        )
    )


def approve(path, incumbent_report, allow_provisional=False):
    path = path.resolve()
    artifact = json.loads(path.read_text(encoding="utf-8"))
    kind, mode = artifact["dataset"], artifact["mode"]
    if kind not in KINDS or mode not in MODES:
        raise ValueError("Некорректный тип/режим")
    load_artifact(path, pipeline(kind, mode).extractor, kind, mode)
    test = json.loads((path.parent / "test_summary.json").read_text(encoding="utf-8"))
    if test["prompt_sha256"] != artifact["prompt_sha256"] or test["execution_errors"]:
        raise ValueError("Test не подтвержден или содержит ошибки")
    from app.mlops.versions import (
        check_promotion,
        set_active,
        file_hash,
        describe_pipeline,
    )

    if incumbent_report is None:
        raise ValueError(
            "Для внедрения укажите --incumbent-report: полный Test текущей рабочей "
            "версии"
        )
    incumbent = json.loads(incumbent_report.read_text(encoding="utf-8-sig"))
    evidence = check_promotion(
        test, incumbent, kind, allow_provisional=allow_provisional
    )
    candidate = pipeline(kind, mode)
    candidate.extractor.prompt = artifact["prompt"]
    candidate.extractor.prompt_name += ":" + artifact["prompt_sha256"][:12]
    if (
        test["selection"][kind]["identity"]["version"]
        != describe_pipeline(kind, "gigachat", candidate)["version"]
    ):
        raise ValueError("Test кандидата устарел относительно конфигурации/кода")
    from app.configuration import ConfigurationLoader

    if (
        ConfigurationLoader().get_pipeline(kind)["processing"]["extractor"]
        != "gigachat"
    ):
        raise ValueError("В текущем Pipeline выбран не GigaChat")
    current = describe_pipeline(kind, "gigachat", create_configured_extractor(kind))
    if (
        incumbent["selection"][kind].get("identity", {}).get("version")
        != current["version"]
    ):
        raise ValueError("Отчет Test относится не к текущему промпту/режиму")
    evidence.update(
        candidate_report_sha256=file_hash(path.parent / "test_summary.json"),
        incumbent_report_sha256=file_hash(incumbent_report),
    )
    target = (
        ROOT / "prompts_registry" / kind / mode / (artifact["prompt_sha256"] + ".json")
    )
    write_json(target, artifact)
    set_active(
        ACTIVE,
        kind,
        {"mode": mode, "artifact": str(target.relative_to(ROOT))},
        action="approve",
        evidence=evidence,
    )
    print(f"Activated: {kind}/{mode} {target.name}; restart application")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(*KINDS, "all"), default="all")
    p.add_argument("--mode", choices=(*MODES, "all"), default="all")
    p.add_argument("--optimizer", choices=(*OPTIMIZERS, "all"), default="all")
    p.add_argument("--config", type=Path, default=ROOT / "configs/optimization.yaml")
    p.add_argument("--splits", type=Path, default=SPLITS)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--max-api-calls", type=int)
    p.add_argument("--allow-api", action="store_true")
    p.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Подтверждение: все данные и эталоны синтетические",
    )
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument(
        "--incumbent-report",
        type=Path,
        help="Независимый Test текущего экстрактора для утверждения",
    )
    p.add_argument(
        "--allow-provisional-reference",
        action="store_true",
        help="Явно принять непроверенный нормализованный эталон (учебный режим)",
    )
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--test-artifact", type=Path)
    actions.add_argument("--approve-artifact", type=Path)
    actions.add_argument("--comparison-only", action="store_true")
    args = p.parse_args()
    if args.comparison_only:
        comparison(args.output)
        return
    if args.approve_artifact:
        approve(
            args.approve_artifact,
            args.incumbent_report,
            args.allow_provisional_reference,
        )
        return
    if not args.allow_api or not args.synthetic_only:
        p.error(
            "Нужны --allow-api и --synthetic-only. Используйте только учебные данные."
        )
    if args.test_artifact:
        test_artifact(args)
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_api_calls is not None:
        config["max_api_calls"] = args.max_api_calls
    if config["max_api_calls"] <= 0:
        p.error("Бюджет должен быть положительным")

    def selected(field, value):
        return config[field] if value == "all" else [value]

    for kind, mode, name in itertools.product(
        selected("datasets", args.dataset),
        selected("modes", args.mode),
        selected("optimizers", args.optimizer),
    ):
        run_one(args, config, kind, mode, name)
        comparison(args.output)


if __name__ == "__main__":
    main()
