"""Build a new Train version from reviewed RAW labels; never modify held-out splits."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import re
import shutil
import tempfile
import zipfile

from app.mlops.versions import file_hash, write_json
from scripts.split_datasets import KINDS, read, fingerprint, stats

SPLITS = ("train", "validation", "validation_pilot", "test")


def load_pair(root, kind, split):
    folder = Path(root) / kind / split
    raw, norm = (
        read(folder / f"orders_{mode}.jsonl") for mode in ("raw", "normalized")
    )
    manifest = json.loads(
        (folder.parent / "manifest.json").read_text(encoding="utf-8-sig")
    )
    ids = [r["example_id"] for r in raw]
    if ids != manifest["splits"][split]["example_ids"] or any(
        r["message_type"] != kind for r in raw
    ):
        raise ValueError(f"Некорректный состав выборки: {kind}/{split}")
    index = {r["example_id"]: r for r in norm}
    if set(index) != set(ids) or any(
        index[r["example_id"]].get("raw_sha256") != fingerprint(r) for r in raw
    ):
        raise ValueError(f"Raw и Normalized не совпадают: {kind}/{split}")
    return raw, [index[i] for i in ids]


def verified_split(input_path, normalized_path, kind, split, records):
    (
        "An explicit Test/Validation label cannot be assigned "
        "to an arbitrary input file."
    )
    input_path, normalized_path = (
        Path(input_path).resolve(),
        Path(normalized_path).resolve(),
    )
    folder = input_path.parent
    if (
        input_path.name != "orders_raw.jsonl"
        or normalized_path != folder / "orders_normalized.jsonl"
        or folder.name != split
        or folder.parent.name != kind
    ):
        raise ValueError(
            "Укажите оба оригинальных файла выбранного split из одной папки"
        )
    raw, _ = load_pair(folder.parents[1], kind, split)
    if [r["example_id"] for r in records] != [
        r["example_id"] for r in raw
    ] or records != raw:
        raise ValueError("Для зафиксированной оценки нужен весь split, --limit 0")
    return {
        "split": split,
        "complete": True,
        "raw_sha256": file_hash(input_path),
        "normalized_sha256": file_hash(normalized_path),
    }


def customer_keys(record):
    keys = set()
    for order in record["expected"]["orders"]:
        for lead in order["leads"]:
            for phone in lead["phones"]:
                digits = re.sub(r"[^0-9]", "", phone)
                if len(digits) == 10:
                    digits = "8" + digits
                elif len(digits) == 11 and digits.startswith("7"):
                    digits = "8" + digits[1:]
                if len(digits) >= 8:
                    keys.add(("phone", digits))
    # Conservative duplicate check. Normalized text equality detects copied
    # contexts even if the operational database uses a different message ID.
    for message in record["messages"]:
        text = " ".join(message["text"].casefold().split())
        if text:
            keys.add(("text", text))
    return keys


def reviewed_candidates(rows):
    """Latest reviewed annotation per original context. Conflicts are excluded."""
    groups = {}
    for row in rows:
        if (
            row["kind"] not in KINDS
            or row["expected_raw"] is None
            or row["expected_normalized"] is None
        ):
            continue
        groups.setdefault(row["context_key"], []).append(row)
    out, conflicts = [], 0
    for values in groups.values():
        first = values[0]
        if any(
            (v["kind"], v["expected_raw"], v["expected_normalized"])
            != (first["kind"], first["expected_raw"], first["expected_normalized"])
            for v in values[1:]
        ):
            conflicts += 1
            continue
        out.append(first)
    return out, conflicts


def from_review(row, id_map, next_id):
    messages = deepcopy(row["messages"])
    for message in messages:
        old = message["id"]
        if old not in id_map:
            id_map[old] = next_id[0]
            next_id[0] += 1
        message["id"] = id_map[old]

    def orders(values):
        values = deepcopy(values)
        for order in values:
            order["source_message_ids"] = [
                id_map[i] for i in order["source_message_ids"]
            ]
        return values

    kind = row["kind"]
    raw = {
        "example_id": kind + ":feedback:" + row["context_key"],
        "message_type": kind,
        "context_id": "feedback:" + row["context_key"],
        "messages": messages,
        "expected": {"orders": orders(row["expected_raw"])},
    }
    norm = {
        **raw,
        "expected": {"orders": orders(row["expected_normalized"])},
        "raw_sha256": fingerprint(raw),
        "reference_status": "reviewed",
        "review_issues": [],
    }
    return raw, norm


def write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def prepare_retraining(store, source, output, *, minimum=20):
    (
        "All output remains local; a separate command allows "
        "deliberate synthetic export."
    )
    if minimum < 1:
        raise ValueError("Минимум новых примеров должен быть положительным")
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output == source or source in output.parents:
        raise ValueError("Выберите новую папку вне исходной выборки")
    pairs = {(k, s): load_pair(source, k, s) for k in KINDS for s in SPLITS}
    all_base = [r for pair in pairs.values() for r in pair[0]]
    # Both kinds are checked globally. Validation Pilot is a subset of Validation.
    heldout = {
        key
        for (k, s), pair in pairs.items()
        if s != "train"
        for r in pair[0]
        for key in customer_keys(r)
    }
    train_keys = {
        key
        for (k, s), pair in pairs.items()
        if s == "train"
        for r in pair[0]
        for key in customer_keys(r)
    }
    train_ids = {
        r["example_id"]
        for (k, s), pair in pairs.items()
        if s == "train"
        for r in pair[0]
    }
    next_id = [max((m["id"] for r in all_base for m in r["messages"]), default=0) + 1]
    id_map, accepted = {}, {k: [] for k in KINDS}
    counts = Counter()
    reviewed, conflicts = reviewed_candidates(store.latest(reviewed=True))
    counts["conflicting_reviews"] = conflicts
    for row in reviewed:
        kind = row["kind"]
        preview = {
            "messages": row["messages"],
            "expected": {"orders": row["expected_raw"]},
        }
        keys = customer_keys(preview)
        if keys & heldout:
            counts["heldout_overlap"] += 1
            continue
        # Customer overlap within Train is allowed, but duplicate text is not.
        if kind + ":feedback:" + row["context_key"] in train_ids or any(
            k[0] == "text" for k in keys & train_keys
        ):
            counts["train_duplicate"] += 1
            continue
        raw, norm = from_review(row, id_map, next_id)
        accepted[kind].append((raw, norm))
        train_keys.update(keys)
    total = sum(len(v) for v in accepted.values())
    if total < minimum:
        raise ValueError(
            f"Готовых новых примеров {total}; требуется {minimum}. Исключено: "
            f"{dict(counts)}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage output in a temporary directory, publish only a complete dataset.
    tmp = Path(tempfile.mkdtemp(prefix=".retraining-", dir=output.parent))
    try:
        for kind in KINDS:
            shutil.copytree(source / kind, tmp / kind)
            train, norm = pairs[kind, "train"]
            additions = accepted[kind]
            new_raw = train + [a for a, _ in additions]
            new_norm = norm + [b for _, b in additions]
            folder = tmp / kind / "train"
            write_jsonl(folder / "orders_raw.jsonl", new_raw)
            write_jsonl(folder / "orders_normalized.jsonl", new_norm)
            manifest_path = tmp / kind / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            manifest["algorithm_version"] = (
                str(manifest.get("algorithm_version", "")) + "+reviewed_feedback"
            )
            manifest["parent_manifest_sha256"] = file_hash(
                source / kind / "manifest.json"
            )
            manifest["splits"]["train"] = {
                "stats": stats(new_raw),
                "example_ids": [r["example_id"] for r in new_raw],
            }
            manifest["feedback_added"] = len(additions)
            manifest["ratios"] = {
                s: len(manifest["splits"][s]["example_ids"])
                / sum(
                    len(manifest["splits"][p]["example_ids"])
                    for p in ("train", "validation", "test")
                )
                for s in ("train", "validation", "test")
            }
            # Keep original input hash as parent provenance and record new Train hashes.
            manifest["train_sha256"] = {
                p.name: file_hash(p) for p in folder.iterdir() if p.is_file()
            }
            write_json(manifest_path, manifest)
            for split in ("validation", "validation_pilot", "test"):
                for name in ("orders_raw.jsonl", "orders_normalized.jsonl"):
                    if file_hash(source / kind / split / name) != file_hash(
                        tmp / kind / split / name
                    ):
                        raise RuntimeError("Held-out split был изменен")
        report = {
            "source": str(source),
            "examples_added": total,
            "by_kind": {k: len(v) for k, v in accepted.items()},
            "excluded": dict(counts),
            "heldout_unchanged": True,
            "privacy": "local_only_until_human_confirms_synthetic_or_deidentified",
        }
        write_json(tmp / "retraining_manifest.json", report)
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return report


def colab_archive(source, output, *, synthetic_only):
    if not synthetic_only:
        raise ValueError(
            "Внешняя передача разрешена только после ручной проверки "
            "учебных/обезличенных данных"
        )
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Архив уже существует; выберите новое имя")
    for kind in KINDS:
        for split in ("train", "validation"):
            load_pair(source, kind, split)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for kind in KINDS:
            for split in ("train", "validation"):
                # Test is deliberately not uploaded to the training notebook.
                path = source / kind / split / "orders_raw.jsonl"
                z.write(path, f"splits/{kind}/{split}/{path.name}")
    return output
