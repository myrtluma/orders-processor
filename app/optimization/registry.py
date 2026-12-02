"""Versioned prompt artifacts; no DSPy dependency in the working pipeline."""

import hashlib
import json
from pathlib import Path

from app.configuration.files import write_json

__all__ = ["ACTIVE", "ROOT", "digest", "write_json", "load_artifact", "apply_active"]

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ROOT / "configs" / "active_prompts.json"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_artifact(path, extractor, kind, mode):
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if (artifact["dataset"], artifact["mode"]) != (kind, mode):
        raise ValueError("Версия промпта не соответствует типу или режиму")
    if artifact["base_sha256"] != digest(extractor.prompt):
        raise ValueError(
            "Исходный промпт изменился; требуется повторная проверка версии"
        )
    if artifact["model"] != extractor.provider.model:
        raise ValueError("Версия промпта проверялась с другой моделью")
    if artifact["prompt_sha256"] != digest(artifact["prompt"]):
        raise ValueError("Нарушена целостность промпта")
    return artifact


def apply_active(extractor, kind, mode):
    if not ACTIVE.exists():
        return
    selected = json.loads(ACTIVE.read_text(encoding="utf-8")).get(kind)
    if not selected or selected["mode"] != mode:
        return
    path = ROOT / selected["artifact"]
    artifact = load_artifact(path, extractor, kind, mode)
    extractor.prompt = artifact["prompt"]
    extractor.prompt_name += ":" + artifact["prompt_sha256"][:12]
