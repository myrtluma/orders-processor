"""Operational metrics only. Never export message text, identifiers or contact data."""

from contextlib import contextmanager
import logging
from time import perf_counter

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    Gauge,
    start_http_server,
)

LOG = logging.getLogger(__name__)
KINDS = ("standard_template", "nonstandard_template", "free_form", "ignored")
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
    "comment",
)


def _safe(fn, *args, **kwargs):
    """An instrumentation failure must not change processing outcomes."""
    try:
        return fn(*args, **kwargs)
    except Exception:
        LOG.warning("Monitoring update failed", exc_info=False)


def _kind(value):
    return value if value in KINDS else "other"


class Monitoring:
    def __init__(self, lifecycle=None):
        self.lifecycle = lifecycle
        self.registry = CollectorRegistry()

        def counter(name, description, labels):
            return Counter(
                "orders_" + name, description, labels, registry=self.registry
            )

        def hist(name, description, labels, buckets):
            return Histogram(
                "orders_" + name,
                description,
                labels,
                buckets=buckets,
                registry=self.registry,
            )

        self.messages = counter(
            "incoming_messages", "Committed unique incoming messages", ["message_type"]
        )
        self.message_length = hist(
            "message_length_chars",
            "Length of new incoming messages",
            ["message_type"],
            (25, 50, 100, 200, 400, 800, 1600, 3200, 6400),
        )
        self.contexts = counter(
            "extraction_attempts",
            "Extraction invocations, including processing retries",
            ["message_type", "extractor", "mode", "outcome"],
        )
        self.context_size = hist(
            "context_messages",
            "Messages per extraction attempt",
            ["message_type"],
            (1, 2, 3, 5, 8, 13, 21, 34),
        )
        self.context_chars = hist(
            "context_chars",
            "Text length per extraction attempt",
            ["message_type"],
            (50, 100, 200, 400, 800, 1600, 3200, 6400, 12800),
        )
        self.latency = hist(
            "extraction_seconds",
            "Extraction plus normalization and validation duration",
            ["message_type", "extractor", "mode"],
            (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 160),
        )
        self.extracted = counter(
            "extracted",
            "Accepted output orders before persistence, including retries",
            ["message_type", "extractor", "mode"],
        )
        self.rejected = counter(
            "rejected",
            "Orders rejected in the extraction pipeline",
            ["message_type", "extractor", "mode"],
        )
        self.repaired = counter(
            "repaired_fields",
            "Optional fields repaired by validator",
            ["message_type", "extractor", "mode"],
        )
        self.tokens = counter(
            "tokens",
            "Reported model token counts (including cached input)",
            ["message_type", "extractor", "mode", "token_type"],
        )
        self.api_attempts = counter(
            "reported_model_attempts",
            "Provider attempts reported in metadata (may be incomplete on transport "
            "failure)",
            ["message_type", "extractor", "mode"],
        )
        self.fields = counter(
            "field_present",
            "Accepted predicted orders containing a field; not accuracy",
            ["message_type", "extractor", "mode", "field"],
        )
        self.skips = counter(
            "prefilter_skips",
            "Inputs skipped before provider call",
            ["message_type", "extractor", "mode"],
        )
        self.errors = counter(
            "extraction_errors",
            "Failed extraction invocations by stage",
            ["message_type", "extractor", "mode", "stage"],
        )
        self.registered = counter(
            "registered", "Orders committed to database", ["scope"]
        )
        self.persistence_errors = counter(
            "persistence_errors", "Failed order persistence operations", ["scope"]
        )
        self.assigned = counter(
            "assigned", "Newly assigned orders committed to database", []
        )
        self.assignment_errors = counter(
            "assignment_errors", "Failed assignment attempts", []
        )
        self.quality = Gauge(
            "orders_reviewed_entity_f1",
            "Micro F1 from explicitly evaluated labeled data, not live inference",
            ["message_type", "extractor", "mode", "split"],
            registry=self.registry,
        )
        self.quality_examples = Gauge(
            "orders_reviewed_examples",
            "Number of examples in last explicitly evaluated labeled set",
            ["message_type", "extractor", "mode", "split"],
            registry=self.registry,
        )
        if lifecycle is not None:
            version_labels = ["message_type", "extractor", "mode", "version"]

            def gauge(name, description, labels=version_labels):
                return Gauge(
                    "orders_" + name, description, labels, registry=self.registry
                )

            self.lifecycle_window = gauge(
                "drift_window_examples",
                "Unique successful contexts in recent version window",
            )
            self.lifecycle_baseline = gauge(
                "drift_baseline_available",
                "Matching reference prediction profile available",
            )
            self.lifecycle_pending = gauge(
                "feedback_pending", "Latest unreviewed prediction snapshots"
            )
            self.lifecycle_reviewed = gauge(
                "feedback_reviewed", "Unique explicitly reviewed contexts"
            )
            self.lifecycle_review_ready = gauge(
                "feedback_review_ready", "Minimum reviewed sample count reached"
            )
            self.lifecycle_f1 = gauge(
                "reviewed_version_entity_f1",
                "Micro F1 on selected reviewed contexts, not full stream",
            )
            feature_labels = [*version_labels, "feature"]
            self.drift_ready = gauge(
                "drift_ready",
                "Both distributions have sufficient observations",
                feature_labels,
            )
            self.drift_distance = gauge(
                "drift_distance",
                "Total variation distance between reference and recent distributions",
                feature_labels,
            )
            self.drift_alert = gauge(
                "drift_alert",
                "Distribution distance exceeds configured threshold; not quality loss",
                feature_labels,
            )
        for kind in KINDS:
            self.messages.labels(kind)
        for scope in ("message", "group"):
            self.registered.labels(scope)
            self.persistence_errors.labels(scope)

    def record_message(self, kind, text):
        self.messages.labels(_kind(kind)).inc()
        self.message_length.labels(_kind(kind)).observe(len(text))

    def _record_extraction(self, labels, messages, elapsed, result, error):
        kind, _, _ = labels
        self.context_size.labels(kind).observe(len(messages))
        self.context_chars.labels(kind).observe(
            sum(len(m.get("text", "")) for m in messages)
        )
        self.latency.labels(*labels).observe(elapsed)
        metadata = (
            (result or {}).get("metadata")
            if error is None
            else getattr(error, "metadata", None)
        ) or {}
        for name in (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "total_tokens",
        ):
            value = (metadata.get("usage") or {}).get(name)
            if isinstance(value, (int, float)) and value >= 0:
                self.tokens.labels(*labels, name).inc(value)
        self.api_attempts.labels(*labels).inc(len(metadata.get("attempts") or []))
        if error is not None:
            self.contexts.labels(*labels, "error").inc()
            stage = metadata.get("failure_stage")
            if stage not in ("input_schema", "postprocessing", "provider"):
                stage = "unknown"
            self.errors.labels(*labels, stage).inc()
            return
        orders = result["orders"]
        self.contexts.labels(*labels, "order" if orders else "no_order").inc()
        self.extracted.labels(*labels).inc(len(orders))
        self.rejected.labels(*labels).inc(len(metadata.get("rejected_orders") or []))
        self.repaired.labels(*labels).inc(len(metadata.get("repaired_fields") or []))
        if metadata.get("skip_reason"):
            self.skips.labels(*labels).inc()
        for field in FIELDS:
            present = 0
            for order in orders:
                if field in ("lead_name", "lead_phone"):
                    key = "name" if field == "lead_name" else "phones"
                    filled = any(lead.get(key) for lead in order.get("leads", []))
                else:
                    filled = order.get(field) not in (None, "", [])
                present += bool(filled)
            self.fields.labels(*labels, field).inc(present)

    def refresh_lifecycle(self):
        if self.lifecycle is not None:
            _safe(self.lifecycle.refresh, self)

    def wrap_extractor(self, kind, name, extractor):
        return ObservedExtractor(self, _kind(kind), name, extractor)

    def wrap_messages(self, repository, classify):
        return ObservedMessages(self, repository, classify)

    def wrap_orders(self, repository):
        return ObservedOrders(self, repository)

    def wrap_assignments(self, repository):
        return ObservedAssignments(self, repository)

    def publish_reviewed_quality(self, *, kind, extractor, mode, split, f1, examples):
        """Call only with an evaluator result on labeled data (future feedback loop)."""
        if split not in ("validation", "validation_pilot", "test", "reviewed_live"):
            raise ValueError("Unknown labeled evaluation split")
        if not 0 <= f1 <= 1 or examples < 1:
            raise ValueError("Invalid quality metric")
        labels = (_kind(kind), extractor, mode, split)
        self.quality.labels(*labels).set(f1)
        self.quality_examples.labels(*labels).set(examples)

    @contextmanager
    def serve(self, host="0.0.0.0", port=8000):
        server, thread = start_http_server(port, addr=host, registry=self.registry)
        try:
            yield self
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


class _Observed:
    def __init__(self, monitor, target):
        self.monitor, self.target = monitor, target

    def __getattr__(self, name):
        return getattr(self.target, name)


class ObservedExtractor(_Observed):
    def __init__(self, monitor, kind, name, target):
        super().__init__(monitor, target)
        self.labels = (kind, name, getattr(target, "output_mode", "unknown"))
        self.identity = (
            monitor.lifecycle.register(kind, name, target)
            if monitor.lifecycle is not None
            else None
        )

    def extract_group(self, messages, **kwargs):
        start = perf_counter()
        try:
            if self.identity is not None:
                kwargs["capture_extracted"] = True
            result = self.target.extract_group(messages, **kwargs)
        except Exception as error:
            _safe(
                self.monitor._record_extraction,
                self.labels,
                messages,
                perf_counter() - start,
                None,
                error,
            )
            raise
        _safe(
            self.monitor._record_extraction,
            self.labels,
            messages,
            perf_counter() - start,
            result,
            None,
        )
        if self.identity is not None:
            _safe(self.monitor.lifecycle.capture, self.identity, messages, result)
        return result


class ObservedMessages(_Observed):
    def __init__(self, monitor, target, classify):
        super().__init__(monitor, target)
        self.classify = classify

    async def register(self, **kwargs):
        result = await self.target.register(**kwargs)
        if result.get("is_new"):

            def record():
                text = kwargs["text"]
                self.monitor.record_message(self.classify(text), text)

            _safe(record)
        return result


class ObservedOrders(_Observed):
    async def _save(self, scope, fn, *args, **kwargs):
        try:
            result = await fn(*args, **kwargs)
        except Exception:
            _safe(lambda: self.monitor.persistence_errors.labels(scope).inc())
            raise
        _safe(
            lambda: self.monitor.registered.labels(scope).inc(len(result["order_ids"]))
        )
        return result

    async def save_result(self, *args, **kwargs):
        return await self._save("message", self.target.save_result, *args, **kwargs)

    async def save_group_result(self, *args, **kwargs):
        return await self._save("group", self.target.save_group_result, *args, **kwargs)


class ObservedAssignments(_Observed):
    async def assign(self, *args, **kwargs):
        try:
            result = await self.target.assign(*args, **kwargs)
        except Exception:
            _safe(self.monitor.assignment_errors.inc)
            raise
        if result.get("assigned_now"):
            _safe(self.monitor.assigned.inc)
        return result
