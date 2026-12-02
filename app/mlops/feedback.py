"""Local, opt-in capture of immutable prediction snapshots and human reviews."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from contextlib import contextmanager


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda x: x.isoformat() if isinstance(x, datetime) else str(x),
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def feedback_path(database):
    path = Path(database)
    return path.with_name(path.stem + ".mlops.sqlite3")


class FeedbackStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(
                "\n"
                "                CREATE TABLE IF NOT EXISTS observations (\n"
                "                    id TEXT PRIMARY KEY, context_key TEXT NOT NULL, "
                "captured_at TEXT NOT NULL,\n"
                "                    kind TEXT NOT NULL, extractor TEXT NOT NULL, mode "
                "TEXT NOT NULL,\n"
                "                    version TEXT NOT NULL, identity TEXT NOT NULL, "
                "messages TEXT NOT NULL,\n"
                "                    raw_prediction TEXT, normalized_prediction TEXT "
                "NOT NULL, features TEXT NOT NULL,\n"
                "                    rejected INTEGER NOT NULL);\n"
                "                CREATE INDEX IF NOT EXISTS obs_group ON "
                "observations(kind, extractor, mode, version, captured_at);\n"
                "                CREATE TABLE IF NOT EXISTS reviews (\n"
                "                    observation_id TEXT PRIMARY KEY REFERENCES "
                "observations(id),\n"
                "                    reviewed_at TEXT NOT NULL, reviewer TEXT NOT NULL,"
                " decision TEXT NOT NULL,\n"
                "                    expected_raw TEXT, expected_normalized TEXT);\n"
                "            "
            )

    @contextmanager
    def connect(self):
        c = sqlite3.connect(self.path, timeout=15)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            with c:
                yield c
        finally:
            c.close()

    def capture(self, identity, messages, result):
        from app.mlops.drift import features

        # Only successful extraction outcomes (including genuine no-order).
        messages = json.loads(canonical(messages))
        context = digest(messages)
        raw = result.get("extracted_orders") if identity["mode"] == "raw" else None
        normalized = result["orders"]
        rejected = len((result.get("metadata") or {}).get("rejected_orders") or [])
        key = digest([context, identity["version"], raw, normalized, rejected])
        with self.connect() as c:
            c.execute(
                "INSERT OR IGNORE INTO observations\n"
                "                (id,context_key,captured_at,kind,extractor,mode,"
                "version,identity,messages,\n"
                "                 raw_prediction,normalized_prediction,features,"
                "rejected) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    context,
                    utc(),
                    identity["kind"],
                    identity["extractor"],
                    identity["mode"],
                    identity["version"],
                    canonical(identity),
                    canonical(messages),
                    None if raw is None else canonical(raw),
                    canonical(normalized),
                    canonical(features(messages, normalized, rejected)),
                    rejected,
                ),
            )
        return key

    @staticmethod
    def decode(row):
        result = dict(row)
        for name in (
            "identity",
            "messages",
            "raw_prediction",
            "normalized_prediction",
            "features",
            "expected_raw",
            "expected_normalized",
        ):
            if name in result and result[name] is not None:
                result[name] = json.loads(result[name])
        return result

    def latest(self, *, kind=None, version=None, window=None, reviewed=False):
        where, params = [], []
        if kind:
            where.append("o.kind=?")
            params.append(kind)
        if version:
            where.append("o.version=?")
            params.append(version)
        if reviewed:
            where.append("r.decision IN ('confirm','correct')")
        sql = (
            "SELECT o.*, r.decision, r.reviewer, r.reviewed_at, r.expected_raw, "
            "r.expected_normalized\n"
            "                 FROM observations o LEFT JOIN reviews r ON "
            "r.observation_id=o.id"
        )
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY o.captured_at DESC, o.id DESC"
        # For drift count each context/version once; for quality use latest reviewed
        # snapshot
        # per context/version. Retries with identical output never create new rows.
        seen, rows = set(), []
        with self.connect() as c:
            for row in c.execute(sql, params):
                key = (row["context_key"], row["version"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(self.decode(row))
                if window and len(rows) >= window:
                    break
        return rows

    def identities(self):
        with self.connect() as c:
            return [
                json.loads(r[0])
                for r in c.execute(
                    "SELECT DISTINCT identity FROM observations ORDER BY identity"
                )
            ]

    def pending_count(self, version):
        with self.connect() as c:
            return c.execute(
                "WITH ranked AS (\n"
                "                SELECT id, ROW_NUMBER() OVER (PARTITION BY "
                "context_key,version ORDER BY captured_at DESC,id DESC) AS rn\n"
                "                FROM observations WHERE version=?)\n"
                "                SELECT COUNT(*) FROM ranked LEFT JOIN reviews r ON "
                "ranked.id=r.observation_id\n"
                "                WHERE rn=1 AND r.observation_id IS NULL",
                (version,),
            ).fetchone()[0]

    def pending(self, *, kind=None, limit=20):
        rows = [r for r in self.latest(kind=kind) if r["decision"] is None]
        positive = [r for r in rows if r["normalized_prediction"]]
        negative = [r for r in rows if not r["normalized_prediction"]]
        # Deliberately include predicted negatives: otherwise false negatives cannot be
        # measured.
        chosen = positive[: (limit + 1) // 2] + negative[: limit // 2]
        ids = {r["id"] for r in chosen}
        chosen += [r for r in rows if r["id"] not in ids][: limit - len(chosen)]
        return chosen

    def export_review(self, *, kind=None, limit=20):
        return [
            {
                k: row[k]
                for k in (
                    "id",
                    "identity",
                    "messages",
                    "raw_prediction",
                    "normalized_prediction",
                    "rejected",
                )
            }
            | {
                "review": {
                    "decision": "pending",
                    "expected_raw": row["raw_prediction"],
                    "expected_normalized": row["normalized_prediction"],
                }
            }
            for row in self.pending(kind=kind, limit=limit)
        ]

    def import_review(self, items, reviewer, validate=None):
        if not reviewer.strip():
            raise ValueError("Укажите проверяющего")
        if validate is None:
            validate = validate_review
        inserted = 0
        with self.connect() as c:
            for item in items:
                review = item["review"]
                decision = review["decision"]
                if decision == "pending":
                    continue
                if decision not in (
                    "confirm",
                    "correct",
                    "customer_change",
                    "unusable",
                ):
                    raise ValueError("Неизвестный тип проверки")
                row = c.execute(
                    "SELECT * FROM observations WHERE id=?", (item["id"],)
                ).fetchone()
                if row is None:
                    raise ValueError("Неизвестная запись обратной связи")
                row = self.decode(row)
                raw, norm = review.get("expected_raw"), review.get(
                    "expected_normalized"
                )
                if decision in ("confirm", "correct"):
                    if decision == "confirm" and (
                        norm != row["normalized_prediction"]
                        or (
                            row["raw_prediction"] is not None
                            and raw != row["raw_prediction"]
                        )
                    ):
                        raise ValueError(
                            "Измененный результат требует decision=correct"
                        )
                    validate(row, raw, norm)
                else:
                    # Changed customer requirements are not model errors or training
                    # labels.
                    raw = norm = None
                values = (
                    decision,
                    None if raw is None else canonical(raw),
                    None if norm is None else canonical(norm),
                )
                existing = c.execute(
                    "SELECT decision,expected_raw,expected_normalized FROM reviews "
                    "WHERE observation_id=?",
                    (row["id"],),
                ).fetchone()
                if existing:
                    if tuple(existing) != values:
                        raise ValueError(
                            "Запись уже проверена; повторное изменение запрещено"
                        )
                    continue
                c.execute(
                    "INSERT INTO reviews VALUES (?,?,?,?,?,?)",
                    (row["id"], utc(), reviewer, *values),
                )
                inserted += 1
        return inserted


def validate_review(row, raw, normalized):
    """Use the production schema/validator, not a second order contract."""
    from jsonschema import Draft202012Validator, FormatChecker
    from app.entities import EntityRegistry
    from app.extraction.schema_builder import SchemaBuilder
    from app.extraction.validation import OrderValidator

    registry = EntityRegistry()
    if not isinstance(normalized, list):
        raise ValueError("Нужен проверенный expected_normalized (список заказов)")
    validator = OrderValidator(registry)
    for order in normalized:
        validator.validate(order, row["messages"])
        if not any(lead["phones"] for lead in order["leads"]):
            raise ValueError("У заказа должен быть телефон заказчика")
    if raw is not None:
        Draft202012Validator(
            SchemaBuilder(registry).build("new_order", output_mode="raw"),
            format_checker=FormatChecker(),
        ).validate({"orders": raw})
        if len(raw) != len(normalized):
            raise ValueError(
                "Raw и Normalized должны содержать одинаковое количество заказов"
            )
        for order in raw:
            OrderValidator.reference_dates(order, row["messages"])
            if not any(lead["phones"] for lead in order["leads"]):
                raise ValueError("В Raw нет телефона заказчика")


def reviewed_metrics(rows):
    # The same evaluator used for GigaChat and GLiNER, including false negatives.
    from scripts.evaluate_extraction import Metrics

    raw, normalized = Metrics(), Metrics()
    for row in rows:
        if row["expected_raw"] is not None and row["raw_prediction"] is not None:
            raw.add(row["expected_raw"], row["raw_prediction"])
        normalized.add(row["expected_normalized"], row["normalized_prediction"])
    return {"raw": raw.report(), "normalized": normalized.report()}
