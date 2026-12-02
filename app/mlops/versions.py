"""Local artifact registry and explicit, reversible model/prompt promotion."""

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from app.configuration.files import write_json as write_json

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_MODELS = ROOT / "configs/active_models.json"
MODEL_REGISTRY = ROOT / "models_registry"
HISTORY = ROOT / "configs/version_history.json"
KINDS = ("nonstandard_template", "free_form")


def read_json(path, default=None):
    p = Path(path)
    if not p.exists() and default is not None:
        return default
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


@lru_cache(maxsize=256)
def _file_hash(path, size, mtime_ns):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hash(path):
    p = Path(path).resolve()
    stat = p.stat()
    return _file_hash(str(p), stat.st_size, stat.st_mtime_ns)


def model_manifest(path):
    path = Path(path).resolve()
    if not path.is_dir() or not (path / "gliner_config.json").is_file():
        raise ValueError(f"Некорректная директория GLiNER: {path}")
    if not any(
        (path / n).is_file() for n in ("pytorch_model.bin", "model.safetensors")
    ):
        raise ValueError("Не найдены веса GLiNER")
    files = {
        str(p.relative_to(path)).replace("\\", "/"): file_hash(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }
    return {"model": path.name, "model_sha256": digest(files), "files": files}


def describe_pipeline(kind, name, pipeline):
    """Version fingerprint excludes credentials, source text and raw prompts."""
    extractor = pipeline.extractor
    provider = getattr(extractor, "provider", None)
    path = getattr(extractor, "model_path", None)
    manifest = {
        "kind": kind,
        "extractor": name,
        "mode": pipeline.output_mode,
        "model": getattr(provider, "model", None)
        or getattr(extractor, "version", None)
        or name,
        "prompt_name": getattr(extractor, "prompt_name", ""),
        "code_sha256": {
            str(p.relative_to(ROOT)): file_hash(p)
            for p in [
                *sorted((ROOT / "app/extraction").glob("*.py")),
                *sorted((ROOT / "app/templates").glob("*.py")),
                *sorted((ROOT / "app/anonymization").glob("*.py")),
                ROOT / "configs/entities.yaml",
                ROOT / "configs/entity_sets.yaml",
                ROOT / "app/config.py",
            ]
            if p.is_file()
        },
    }
    if hasattr(extractor, "prompt"):
        from app.optimization.registry import digest as prompt_digest

        manifest["prompt_sha256"] = prompt_digest(extractor.prompt)
    if path is not None:
        info = model_manifest(path)
        manifest["model_sha256"] = info["model_sha256"]
        manifest["threshold"] = extractor.threshold
        manifest["relation_threshold"] = extractor.relation_threshold
    manifest["version"] = digest(manifest)
    return manifest


def resolved_model_path(kind, default):
    selected = read_json(ACTIVE_MODELS, {}).get(kind)
    if selected is None:
        return ROOT / default
    path = ROOT / selected["path"]
    if model_manifest(path)["model_sha256"] != selected["model_sha256"]:
        raise ValueError(
            "Файлы активной модели изменились; восстановите зарегистрированную версию"
        )
    return path


def _project_relative(path):
    path = Path(path).resolve()
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        raise ValueError(
            "Храните модель внутри проекта, например models/gliner_relex/v2"
        ) from None
    if not relative.parts or relative.parts[0] != "models":
        raise ValueError("Директория модели должна находиться внутри models/")
    return relative.as_posix()


def register_model(path):
    relative = _project_relative(path)
    manifest = {**model_manifest(path), "path": relative}
    target = MODEL_REGISTRY / (manifest["model_sha256"] + ".json")
    if target.exists():
        if read_json(target) != manifest:
            raise ValueError(
                "Артефакт с таким хешем уже зарегистрирован по другому пути"
            )
    else:
        write_json(target, manifest)
    return manifest


def check_promotion(candidate, incumbent, kind, *, allow_provisional=False):
    """Independent, identical holdout + explicit approval. F1 alone is insufficient."""
    if kind not in KINDS:
        raise ValueError(
            "Поддерживаются только нестандартные шаблоны и свободная форма"
        )
    for r in (candidate, incumbent):
        e = r.get("evaluation") or {}
        if (
            e.get("split") != "test"
            or not e.get("complete")
            or not e.get("raw_sha256")
            or not e.get("normalized_sha256")
        ):
            raise ValueError(
                "Для внедрения требуются два полных отчета Test с хешами выборки"
            )
        if set(r.get("selection", {})) != {kind}:
            raise ValueError("Отчет должен содержать один выбранный тип")
        if not allow_provisional and r.get("normalized_reference_status") != [
            "reviewed"
        ]:
            raise ValueError("Нормализованный эталон Test еще не подтвержден человеком")
        if not r["selection"][kind].get("identity", {}).get("version"):
            raise ValueError("Не зафиксирована версия модели/промпта в Test-отчете")
        if r.get("execution_errors") != 0:
            raise ValueError("Отчет содержит ошибки выполнения")
    ce, ie = candidate["evaluation"], incumbent["evaluation"]
    if any(ce[k] != ie[k] for k in ("raw_sha256", "normalized_sha256")):
        raise ValueError("Отчеты рассчитаны на разных выборках Test")
    c, i = (r["metrics"]["normalized"][kind] for r in (candidate, incumbent))
    if (
        candidate["examples"] != incumbent["examples"]
        or c["counts"]["expected_orders"] != i["counts"]["expected_orders"]
    ):
        raise ValueError("Размеры эталонов различаются")
    if c["entity_micro"]["f1"] is None or i["entity_micro"]["f1"] is None:
        raise ValueError("F1 не определен")
    if c["entity_micro"]["f1"] < i["entity_micro"]["f1"]:
        raise ValueError("F1 новой версии ниже текущей")
    if (
        c["detection"]["fn"] > i["detection"]["fn"]
        or c["detection"]["fp"] > i["detection"]["fp"]
    ):
        raise ValueError("Новая версия чаще пропускает заявки или создает ложные")
    if c["counts"]["order_count_correct"] < i["counts"]["order_count_correct"]:
        raise ValueError("Снизилась точность количества заказов")
    if candidate["rejected_orders"] > incumbent["rejected_orders"]:
        raise ValueError("Увеличилось число отклоненных заказов")
    return {
        "candidate_f1": c["entity_micro"]["f1"],
        "incumbent_f1": i["entity_micro"]["f1"],
        "allow_provisional_reference": allow_provisional,
    }


def set_active(path, kind, value, *, action, evidence=None, history_path=None):
    """Keep the old selection, including absence (fallback to the base config)."""
    path = Path(path)
    history_path = Path(history_path or HISTORY)
    selected = read_json(path, {})
    before = selected.get(kind)
    history = read_json(history_path, [])
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "registry": path.name,
        "kind": kind,
        "action": action,
        "before": before,
        "after": value,
        "evidence": evidence or {},
    }
    # Audit is written first; selection is updated atomically as its own file.
    write_json(history_path, [*history, entry])
    if value is None:
        selected.pop(kind, None)
    else:
        selected[kind] = value
    write_json(path, selected)
    return entry


def rollback(path, kind, *, history_path=None):
    path = Path(path)
    history_path = Path(history_path or HISTORY)
    current = read_json(path, {}).get(kind)
    history = read_json(history_path, [])
    prior = next(
        (
            e
            for e in reversed(history)
            if e["registry"] == path.name
            and e["kind"] == kind
            and e["after"] == current
            and e["before"] != current
        ),
        None,
    )
    if prior is None:
        raise ValueError("Нет предыдущей зарегистрированной версии для отката")
    return set_active(
        path, kind, prior["before"], action="rollback", history_path=history_path
    )


def approve_model(
    path, kind, candidate_report, incumbent_report, *, allow_provisional=False
):
    candidate, incumbent = read_json(candidate_report), read_json(incumbent_report)
    evidence = check_promotion(
        candidate, incumbent, kind, allow_provisional=allow_provisional
    )
    manifest = register_model(path)
    selection = candidate["selection"][kind]
    if (
        selection["extractor"] != "gliner_relex"
        or selection["mode"] != "raw"
        or selection.get("identity", {}).get("model_sha256") != manifest["model_sha256"]
    ):
        raise ValueError("Test-отчет не соответствует файлам модели")
    from app.configuration import ConfigurationLoader

    configuration = ConfigurationLoader()
    current_name = configuration.get_pipeline(kind)["processing"]["extractor"]
    # Candidate promotion does not secretly change live routing. Incumbent must
    # match the live component and (for GLiNER) the currently selected weights.
    if incumbent["selection"][kind]["extractor"] != current_name:
        raise ValueError("Отчет текущей модели не соответствует pipelines.yaml")
    if current_name == "gliner_relex":
        default = configuration.get_component("extractors", current_name)["model_path"]
        current_hash = model_manifest(resolved_model_path(kind, default))[
            "model_sha256"
        ]
        if (
            incumbent["selection"][kind].get("identity", {}).get("model_sha256")
            != current_hash
        ):
            raise ValueError("Отчет текущей модели не соответствует активным весам")
    from app.extraction.component_setup import create_configured_extractor

    current = describe_pipeline(kind, current_name, create_configured_extractor(kind))
    if incumbent["selection"][kind]["identity"]["version"] != current["version"]:
        raise ValueError(
            "Test текущего экстрактора устарел относительно конфигурации/кода"
        )
    actual = describe_pipeline(
        kind,
        "gliner_relex",
        create_configured_extractor(
            kind, extractor_name="gliner_relex", output_mode="raw", model_path=path
        ),
    )
    if selection["identity"]["version"] != actual["version"]:
        raise ValueError("Test кандидата устарел относительно весов/конфигурации/кода")
    evidence.update(
        candidate_report_sha256=file_hash(candidate_report),
        incumbent_report_sha256=file_hash(incumbent_report),
    )
    return set_active(
        ACTIVE_MODELS,
        kind,
        {"path": manifest["path"], "model_sha256": manifest["model_sha256"]},
        action="approve",
        evidence=evidence,
    )
