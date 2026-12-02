"""Reproducible, group-aware splits for offline prompt optimization (no API calls)."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/dataset_preparation"
SPLITS = ("train", "validation", "test")
RATIOS = dict(zip(SPLITS, (0.6, 0.2, 0.2)))
KINDS = ("nonstandard_template", "free_form")


def read(path):
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len({r["example_id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate example_id: {path}")
    return rows


def fingerprint(row):
    return hashlib.sha256(
        json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def stratum(row):
    return row["message_type"], min(2, len(row["expected"]["orders"]))


def groups(rows):
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = set()
        for m in row["messages"]:
            keys.add(("message", str(m["id"])))
        if row.get("context_id") is not None:
            keys.add(("context", row["message_type"], str(row["context_id"])))
        # Group shared annotated customer phones, including alternate RU formats.
        for order in row["expected"]["orders"]:
            for lead in order["leads"]:
                for phone in lead["phones"]:
                    digits = re.sub(r"\D", "", phone)
                    if len(digits) == 10:
                        digits = "8" + digits
                    elif len(digits) == 11 and digits[0] == "7":
                        digits = "8" + digits[1:]
                    if len(digits) >= 8:
                        keys.add(("phone", digits))
        for key in sorted(keys):
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[root(i)].append(row)
    return list(result.values())


VERSION = "2.0"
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


def scenario(row):
    m = "1" if len(row["messages"]) == 1 else "n"
    n = len(row["expected"]["orders"])
    return m + "->" + (str(n) if n < 2 else "m")


def features(row):
    kind = row["message_type"]
    orders = row["expected"]["orders"]
    f = {
        (kind, "size"),
        (kind, "scenario", scenario(row)),
        (kind, "status", str(bool(orders))),
    }
    for order in orders:
        f.add((kind, "contacts", str(min(2, len(order["leads"])))))
        for field in FIELDS:
            if order.get(field):
                f.add((kind, "entity", field))
        if any(lead.get("name") for lead in order["leads"]):
            f.add((kind, "entity", "lead_name"))
        if any(lead.get("phones") for lead in order["leads"]):
            f.add((kind, "entity", "lead_phone"))
    subtype = row.get("template_subtype") or row.get("subtype")
    if subtype:
        f.add((kind, "subtype", str(subtype)))
    return Counter({k: 1 for k in f})


def count_features(rows):
    c = Counter()
    for r in rows:
        c.update(features(r))
    return c


def split(rows, seed=42, pinned_ids=()):
    rows = [r for r in rows if r["message_type"] in KINDS]
    pinned = set(pinned_ids)
    ids = {r["example_id"] for r in rows}
    if pinned - ids:
        raise ValueError(f"Unknown pinned IDs: {sorted(pinned-ids)}")
    for kind in KINDS:
        pinned.update(
            r["example_id"] for r in [r for r in rows if r["message_type"] == kind][:10]
        )
    # Global grouping prevents a customer/message from crossing partitions even across
    # types.
    gs = groups(sorted(rows, key=lambda r: r["example_id"]))
    rng = random.Random(seed)
    rng.shuffle(gs)
    total = count_features(rows)
    gc = [count_features(g) for g in gs]
    support = Counter(k for c in gc for k in c)
    assigned = {s: Counter() for s in SPLITS}
    dest = {}
    locked = {i for i, g in enumerate(gs) if any(r["example_id"] in pinned for r in g)}

    def weight(k):
        return {"size": 6, "scenario": 8, "status": 2}.get(k[1], 1)

    def cost(s, k, n):
        v = weight(k) * (n - total[k] * RATIOS[s]) ** 2 / max(1, total[k])
        if k[1] == "scenario" and support[k] >= 3 and n == 0:
            v += 30
        return v

    def delta(s, c, sign):
        return sum(
            cost(s, k, assigned[s][k] + sign * n) - cost(s, k, assigned[s][k])
            for k, n in c.items()
        )

    def place(i, s):
        dest[i] = s
        assigned[s].update(gc[i])

    for i in sorted(locked):
        place(i, "train")
    pending = [i for i in range(len(gs)) if i not in locked]
    pending.sort(
        key=lambda i: (
            min(total[k] for k in gc[i] if k[1] in ("scenario", "size")),
            -len(gs[i]),
        )
    )
    for i in pending:
        place(i, min(SPLITS, key=lambda s: delta(s, gc[i], 1)))
    # Local refinement, preserving group and pinned constraints.
    for _ in range(12):
        changed = False
        for i in pending:
            old = dest[i]
            best = min(
                SPLITS,
                key=lambda s: (
                    0 if s == old else delta(old, gc[i], -1) + delta(s, gc[i], 1)
                ),
            )
            if best != old and delta(old, gc[i], -1) + delta(best, gc[i], 1) < -1e-9:
                assigned[old].subtract(gc[i])
                place(i, best)
                changed = True
        if not changed:
            break
    buckets = {s: [] for s in SPLITS}
    for i, g in enumerate(gs):
        buckets[dest[i]].extend(g)
    for s in SPLITS:
        buckets[s].sort(key=lambda r: r["example_id"])
        random.Random(seed + SPLITS.index(s)).shuffle(buckets[s])
    return buckets, pinned


def pilot(rows, seed, limit=50):
    if len(rows) <= limit:
        return list(rows)
    rng = random.Random(seed)
    remaining = sorted(rows, key=lambda r: r["example_id"])
    rng.shuffle(remaining)
    total = count_features(rows)
    seen = Counter()
    out = []
    # Explicitly cover each scenario; then approximate validation proportions and entity
    # coverage.
    for sc in sorted({scenario(r) for r in rows}):
        r = next(r for r in remaining if scenario(r) == sc)
        remaining.remove(r)
        out.append(r)
        seen.update(features(r))
    while len(out) < limit:

        def score(r):
            return sum(
                (8 if k[1] == "scenario" else 1)
                * (total[k] * limit / len(rows) - seen[k] - 0.5)
                / max(1, total[k])
                + (2 if seen[k] == 0 and k[1] == "entity" else 0)
                for k in features(r)
            )

        r = max(remaining, key=score)
        remaining.remove(r)
        out.append(r)
        seen.update(features(r))
    return out


def stats(rows):
    return {
        "examples": len(rows),
        "orders": sum(len(r["expected"]["orders"]) for r in rows),
        "scenarios": dict(sorted(Counter(scenario(r) for r in rows).items())),
        "features": {
            "/".join(k[1:]): v for k, v in sorted(count_features(rows).items())
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT / "orders_raw.jsonl")
    p.add_argument(
        "--normalized", type=Path, default=DEFAULT / "orders_normalized.jsonl"
    )
    p.add_argument("--output", type=Path, default=DEFAULT / "splits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pin", action="append", default=[])
    a = p.parse_args()
    rows = read(a.input)
    refs = {r["example_id"]: r for r in read(a.normalized)}
    if set(refs) != {r["example_id"] for r in rows} or any(
        refs[r["example_id"]].get("raw_sha256") != fingerprint(r) for r in rows
    ):
        p.error(
            "Raw and Normalized do not match; rebuild/review normalized reference first"
        )
    if a.output.exists():
        p.error("Output directory already exists; choose a new --output")
    buckets, pinned = split(rows, a.seed, a.pin)
    membership = {r["example_id"]: s for s, rs in buckets.items() for r in rs}
    assert (
        len(membership)
        == sum(len(rs) for rs in buckets.values())
        == sum(r["message_type"] in KINDS for r in rows)
    )
    assert all(membership[i] == "train" for i in pinned)
    assert all(
        len({membership[r["example_id"]] for r in g}) == 1
        for g in groups([r for r in rows if r["message_type"] in KINDS])
    )
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in [("raw", a.input), ("normalized", a.normalized)]
    }
    a.output.mkdir(parents=True)
    for kind in KINDS:
        folder = a.output / kind
        folder.mkdir()
        selected = {
            s: [r for r in rs if r["message_type"] == kind] for s, rs in buckets.items()
        }
        selected["validation_pilot"] = pilot(selected["validation"], a.seed)
        manifest = {
            "algorithm_version": VERSION,
            "seed": a.seed,
            "ratios": RATIOS,
            "input_sha256": hashes,
            "message_type": kind,
            "pinned_train_ids": sorted(i for i in pinned if i.startswith(kind + ":")),
            "splits": {},
        }
        for s, records in selected.items():
            d = folder / s
            d.mkdir()
            for name, data in [
                ("orders_raw.jsonl", records),
                ("orders_normalized.jsonl", [refs[r["example_id"]] for r in records]),
            ]:
                (d / name).write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data),
                    encoding="utf-8",
                )
            manifest["splits"][s] = {
                "stats": stats(records),
                "example_ids": [r["example_id"] for r in records],
            }
        manifest["scenario_coverage_warnings"] = [
            {
                "scenario": sc,
                "missing_from": [
                    s
                    for s in SPLITS
                    if sc not in manifest["splits"][s]["stats"]["scenarios"]
                ],
            }
            for sc in sorted({scenario(r) for r in rows if r["message_type"] == kind})
            if any(
                sc not in manifest["splits"][s]["stats"]["scenarios"] for s in SPLITS
            )
        ]
        (folder / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            kind,
            json.dumps(
                {
                    s: {"examples": len(rs), "scenarios": stats(rs)["scenarios"]}
                    for s, rs in selected.items()
                },
                ensure_ascii=False,
            ),
        )
        print("Coverage warnings:", manifest["scenario_coverage_warnings"])
    print(a.output)


if __name__ == "__main__":
    main()
