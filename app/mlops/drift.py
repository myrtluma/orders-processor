"""Bounded, per-version distribution comparison; no source text in profiles."""

from bisect import bisect_right
from collections import Counter

FIELDS = (
    "lead_name",
    "lead_phone",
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


def features(messages, orders, rejected=0):
    """One observation per extraction context, not one observation per message."""
    chars = sum(len(m["text"]) for m in messages)
    result = {
        "context_chars": str(bisect_right((50, 100, 200, 400, 800, 1600, 3200), chars)),
        "context_messages": str(bisect_right((2, 3, 5, 10), len(messages))),
        "order_count": str(min(2, len(orders))),
        "has_rejection": str(int(rejected > 0)),
    }
    # Conditional on an accepted order; do not conflate field drift with changes
    # in the prevalence of positive contexts. All fields are binary per context.
    if orders:
        for field in FIELDS:
            if field in ("lead_name", "lead_phone"):
                key = "name" if field == "lead_name" else "phones"
                present = any(
                    lead.get(key) for o in orders for lead in o.get("leads", [])
                )
            else:
                present = any(o.get(field) not in (None, "", []) for o in orders)
            result["field_" + field] = str(int(present))
    return result


def profile(observations):
    counts = {}
    for observation in observations:
        for feature, value in observation.items():
            counts.setdefault(feature, Counter())[value] += 1
    return {f: dict(c) for f, c in counts.items()}


def distance(reference, current):
    """Total variation distance (0..1), defined for two nonempty distributions."""
    a, b = sum(reference.values()), sum(current.values())
    if not a or not b:
        return None
    return 0.5 * sum(
        abs(reference.get(k, 0) / a - current.get(k, 0) / b)
        for k in reference.keys() | current.keys()
    )


def compare(reference, current, *, threshold=0.2, minimum=30, min_reference=20):
    if not 0 < threshold <= 1 or minimum < 1 or min_reference < 1:
        raise ValueError("Некорректные пороги дрейфа")
    result = {}
    for name in sorted(reference.keys() | current.keys()):
        ref, now = reference.get(name, {}), current.get(name, {})
        nr, nc = sum(ref.values()), sum(now.values())
        ready = nr >= min_reference and nc >= minimum
        score = distance(ref, now) if ready else None
        result[name] = {
            "reference_examples": nr,
            "current_examples": nc,
            "distance": score,
            "status": (
                "insufficient_data"
                if not ready
                else ("drift" if score >= threshold else "stable")
            ),
        }
    return result


def baseline_from_details(records, details, *, kind, extractor, mode, version=None):
    """Compare only actual model predictions, never gold as a prediction baseline."""
    index = {r["example_id"]: r for r in records}
    ids = [d["example_id"] for d in details]
    if len(set(ids)) != len(ids) or set(ids) != set(index):
        raise ValueError("Отчет и выборка не совпадают по example_id")
    observations, names = [], set()
    for d in details:
        r = index[d["example_id"]]
        if (
            r["message_type"] != kind
            or d["message_type"] != kind
            or d["output_mode"] != mode
        ):
            raise ValueError("Отчет не соответствует выбранному типу/режиму")
        if d.get("raw_expected") != r["expected"]["orders"]:
            raise ValueError("Отчет рассчитан на другой разметке")
        if d.get("error") is not None:
            continue
        meta = d.get("metadata") or {}
        model = meta.get("model") or extractor
        prompt = meta.get("prompt_name") or ""
        names.add((model, prompt))
        observations.append(
            features(
                r["messages"],
                d["normalized_predicted"],
                len(meta.get("rejected_orders") or []),
            )
        )
    if len(names) != 1 or not observations:
        raise ValueError("Нужен непустой отчет одной модели и одного промпта")
    model, prompt = next(iter(names))
    return {
        "kind": kind,
        "extractor": extractor,
        "mode": mode,
        "model": model,
        "prompt_name": prompt,
        "version": version,
        "source": "evaluation_predictions",
        "examples": len(observations),
        "profile": profile(observations),
    }


def select_baseline(baselines, identity):
    matching = [
        b
        for b in baselines
        if all(
            b[k] == identity[k]
            for k in ("kind", "extractor", "mode", "model", "prompt_name")
        )
    ]
    exact = [b for b in matching if b.get("version") == identity["version"]]
    if exact:
        return exact[-1], "versioned"
    legacy = [b for b in matching if b.get("version") is None]
    if legacy:
        return legacy[-1], "legacy_model_name"
    return None, "missing_baseline"
