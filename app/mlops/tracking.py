"""Import existing experiment reports into MLflow without rerunning models.
Only aggregate metrics and selected reproducibility metadata are sent to tracking.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

KINDS = ("standard_template", "nonstandard_template", "free_form")
MODES = ("raw", "normalized")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def numbers(value, prefix=""):
    """Do not serialize absent scores as zero, or arbitrary free text as tags."""
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(numbers(v, f"{prefix}.{k}" if prefix else k))
    elif (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        out[prefix] = float(value)
    return out


@dataclass(frozen=True)
class Report:
    experiment: str
    name: str
    identity: str
    params: dict
    metrics: dict
    tags: dict


def find_artifact(path, summary):
    """A copied Windows report may contain an absolute path from another machine."""
    candidates = [path.parent / "artifact.json"]
    for child in sorted(path.parent.glob("*/artifact.json")):
        sibling = child.parent / "summary.json"
        if sibling.is_file() and read_json(sibling) == summary:
            candidates.append(child)
    for p in candidates:
        if p.is_file():
            return read_json(p)
    return {}


def extraction_reports(path, source):
    path = Path(path)
    report = read_json(path)
    metric_groups = report.get("metrics", {})
    artifact = find_artifact(path, report) if source in ("optimization", "test") else {}
    settings = {**artifact, **(report.get("settings") or {})}
    selection = report.get("selection") or {}
    available = {k for stage in metric_groups.values() for k in stage if k in KINDS}
    if settings.get("dataset") in KINDS:
        available.add(settings["dataset"])
    available.update(k for k in selection if k in KINDS)
    if not available:
        raise ValueError(f"No per-type evaluation metrics: {path}")
    result = []
    for kind in sorted(available):
        selected = selection.get(kind, {})
        mode = settings.get("mode") or selected.get("mode")
        if mode not in MODES:
            mode = "raw" if metric_groups.get("raw", {}).get(kind) else "normalized"
        stages = {
            stage: groups[kind]
            for stage, groups in metric_groups.items()
            if kind in groups
        }
        if not stages and len(available) == 1:
            stages = {
                stage: groups["all"]
                for stage, groups in metric_groups.items()
                if "all" in groups
            }
        if not stages:
            continue
        optimizer = settings.get("optimizer")
        method = optimizer or (
            "baseline"
            if source == "baseline"
            else "feedback" if source == "feedback" else "evaluation"
        )
        provider = selected.get("extractor") or ("gigachat" if optimizer else "unknown")
        split = (
            "validation_pilot"
            if source in ("baseline", "optimization")
            else (
                "test"
                if source == "test"
                else (
                    "reviewed_live"
                    if source == "feedback"
                    else (report.get("evaluation") or {}).get("split", "unspecified")
                )
            )
        )
        reference = report.get("normalized_reference_status")
        params = {
            "dataset": kind,
            "mode": mode,
            "method": method,
            "extractor": provider,
            "split": split,
            "reference_status": (
                ",".join(reference)
                if isinstance(reference, list)
                else str(reference or "unknown")
            ),
        }
        identity = selected.get("identity") or {}
        for key in ("version", "model_sha256", "prompt_sha256", "model"):
            if isinstance(identity.get(key), str):
                params[key] = identity[key]
        for key in (
            "model",
            "seed",
            "optimizer",
            "dspy_version",
            "base_sha256",
            "prompt_sha256",
            "demo_count",
        ):
            value = settings.get(key, report.get(key))
            if isinstance(value, (str, int, float, bool)):
                params[key] = value
        for key in ("train_sha256", "validation_sha256", "test_sha256", "code_sha256"):
            value = settings.get(key, report.get(key))
            if isinstance(value, dict):
                # Record digest of the hash map as a stable short parameter.
                params[key + "_manifest"] = fingerprint(value)
        config = settings.get("config") or {}
        for key, value in {
            "max_api_calls": config.get("max_api_calls"),
            **(config.get(optimizer, {}) if optimizer else {}),
        }.items():
            if isinstance(value, (str, int, float, bool)):
                params["optimizer." + key] = value
        if artifact.get("prompt_sha256") and artifact.get("base_sha256"):
            params["prompt_changed"] = (
                artifact["prompt_sha256"] != artifact["base_sha256"]
            )
        metrics = numbers(stages)
        for key in (
            "examples",
            "execution_errors",
            "rejected_orders",
            "repaired_fields",
            "seconds",
            "mean_seconds",
            "cost_known_examples",
            "cost_unknown_examples",
            "optimization_seconds",
        ):
            metrics.update(numbers(report.get(key), "run." + key))
        metrics.update(numbers(report.get("usage", {}), "run.usage"))
        metrics.update(
            numbers(report.get("total_budget", {}), "optimization.total_budget")
        )
        metrics.update(
            numbers(report.get("optimization_budget", {}), "optimization.budget")
        )
        if report.get("estimated_cost_rub") is not None:
            cost_key = (
                "run.known_partial_cost_rub"
                if report.get("cost_unknown_examples")
                else "run.estimated_cost_rub"
            )
            metrics.update(numbers(report["estimated_cost_rub"], cost_key))
        tags = {
            "quality_scope": "end_to_end_orders",
            "source": source,
            "split": split,
            "reference_status": params["reference_status"],
        }
        result.append(
            Report(
                "orders/" + kind + "/extraction",
                f"{method}-{mode}-{split}",
                fingerprint({"report": report, "kind": kind}),
                params,
                metrics,
                tags,
            )
        )
    return result


def collect_reports(results):
    """Exact Baseline reports first; copied optimizer summaries are deduplicated."""
    root = Path(results)
    sources = [
        ("baseline", "summary.json"),
        ("evaluation", "summary.json"),
        ("optimization", "summary.json"),
        ("optimization", "test_summary.json"),
        ("feedback", "summary.json"),
    ]
    seen = set()
    for folder, filename in sources:
        paths = sorted(
            (root / folder).rglob(filename), key=lambda p: (-len(p.parts), str(p))
        )
        for path in paths:
            source = "test" if filename == "test_summary.json" else folder
            for report in extraction_reports(path, source):
                if report.identity not in seen:
                    seen.add(report.identity)
                    yield report


def gliner_reports(path):
    """The notebook evaluates entity values and relation tuples, not complete orders."""
    with zipfile.ZipFile(path) as archive:

        def load(name):
            candidates = [
                p for p in archive.namelist() if Path(p.replace("\\", "/")).name == name
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one {name} in GLiNER reports")
            return json.loads(archive.read(candidates[0]).decode("utf-8-sig"))

        config = load("config.json")
        for stage in ("zero_shot", "fine_tuned"):
            by_kind = load(stage + "_metrics.json")
            for kind, metric in sorted(by_kind.items()):
                if kind not in KINDS:
                    raise ValueError("Unknown GLiNER dataset")
                params = {
                    "dataset": kind,
                    "method": stage,
                    "split": "validation",
                    "extractor": "gliner_relex",
                }
                for key in (
                    "model",
                    "seed",
                    "epochs",
                    "batch_size",
                    "learning_rate",
                    "gliner",
                    "torch",
                    "archive_sha256",
                ):
                    if key in config:
                        params[key] = config[key]
                params["training_dataset"] = (
                    config.get("dataset", "unknown")
                    if stage == "fine_tuned"
                    else "none"
                )
                # Training hyperparameters do not describe the zero-shot run.
                if stage == "zero_shot":
                    for key in ("epochs", "batch_size", "learning_rate"):
                        params.pop(key, None)
                yield Report(
                    "orders/" + kind + "/gliner_entities_relations",
                    stage,
                    fingerprint(
                        {
                            "config": config,
                            "stage": stage,
                            "kind": kind,
                            "metric": metric,
                        }
                    ),
                    params,
                    numbers(metric),
                    {
                        "quality_scope": "entity_relation_only",
                        "source": "colab",
                        "split": "validation",
                    },
                )


class Tracker:
    def __init__(self, uri):
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(uri)
        self.client = MlflowClient(tracking_uri=uri)

    def log(self, report):
        from mlflow.entities import Metric, Param

        client = self.client
        exp = client.get_experiment_by_name(report.experiment)
        experiment_id = (
            exp.experiment_id if exp else client.create_experiment(report.experiment)
        )
        existing = client.search_runs(
            [experiment_id],
            filter_string=(
                f"tags.report_sha256 = '{report.identity}' and attributes.status = "
                f"'FINISHED'"
            ),
            max_results=1,
        )
        if existing:
            return "SKIP", existing[0].info.run_id
        run = client.create_run(
            experiment_id,
            tags={**report.tags, "report_sha256": report.identity},
            run_name=report.name,
        )
        run_id = run.info.run_id
        try:
            now = int(time.time() * 1000)
            metrics = [Metric(k, v, now, 0) for k, v in sorted(report.metrics.items())]
            params = [Param(k, str(v)) for k, v in sorted(report.params.items())]
            # MLflow limits a single metric batch to 1000 entries and params to 100.
            for i in range(0, len(params), 100):
                client.log_batch(run_id, params=params[i : i + 100])
            for i in range(0, len(metrics), 500):
                client.log_batch(run_id, metrics=metrics[i : i + 500])
            client.log_dict(
                run_id,
                {
                    "params": report.params,
                    "metrics": report.metrics,
                    "tags": report.tags,
                    "report_sha256": report.identity,
                },
                "aggregate_report.json",
            )
            client.set_terminated(run_id, "FINISHED")
        except Exception:
            client.set_terminated(run_id, "FAILED")
            raise
        return "LOGGED", run_id
