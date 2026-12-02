import asyncio
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from prometheus_client import generate_latest
from app.mlops.monitoring import Monitoring
from app.mlops.tracking import extraction_reports, collect_reports, gliner_reports


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = Monitoring()

    def value(self, name, labels=None):
        return self.monitor.registry.get_sample_value("orders_" + name, labels or {})

    def test_extraction_counts_and_privacy(self):
        class Extractor:
            output_mode = "raw"

            def extract_group(self, messages):
                return {
                    "orders": [
                        {
                            "leads": [
                                {"name": "secret_name", "phones": ["secret_phone"]}
                            ],
                            "agent_id": "secret_id",
                        }
                    ],
                    "metadata": {
                        "usage": {
                            "input_tokens": 100,
                            "cached_input_tokens": 20,
                            "total_tokens": 130,
                        },
                        "attempts": [{}, {}],
                        "repaired_fields": [{}],
                        "rejected_orders": [{}],
                    },
                }

        wrapper = self.monitor.wrap_extractor("free_form", "gigachat", Extractor())
        wrapper.extract_group([{"id": 42, "text": "secret_text"}])
        labels = {"message_type": "free_form", "extractor": "gigachat", "mode": "raw"}
        self.assertEqual(self.value("extracted_total", labels), 1)
        self.assertEqual(
            self.value("extraction_attempts_total", {**labels, "outcome": "order"}), 1
        )
        self.assertEqual(self.value("repaired_fields_total", labels), 1)
        self.assertEqual(self.value("rejected_total", labels), 1)
        self.assertEqual(self.value("reported_model_attempts_total", labels), 2)
        self.assertEqual(
            self.value("tokens_total", {**labels, "token_type": "total_tokens"}), 130
        )
        self.assertEqual(
            self.value("field_present_total", {**labels, "field": "lead_phone"}), 1
        )
        self.assertEqual(
            self.value("field_present_total", {**labels, "field": "event_date"}), 0
        )
        self.assertNotIn(b"secret_", generate_latest(self.monitor.registry))

    def test_failure_is_not_no_order(self):
        class Extractor:
            def extract_group(self, messages):
                raise ValueError("secret_failure")

        wrapper = self.monitor.wrap_extractor(
            "nonstandard_template", "gigachat", Extractor()
        )
        with self.assertRaises(ValueError):
            wrapper.extract_group([{"text": "secret_text"}])
        labels = {
            "message_type": "nonstandard_template",
            "extractor": "gigachat",
            "mode": "unknown",
        }
        self.assertEqual(
            self.value("extraction_attempts_total", {**labels, "outcome": "error"}), 1
        )
        self.assertEqual(
            self.value("extraction_errors_total", {**labels, "stage": "unknown"}), 1
        )
        self.assertIsNone(
            self.value("extraction_attempts_total", {**labels, "outcome": "no_order"})
        )

    def test_committed_unique_messages_and_orders(self):
        class Messages:
            calls = 0

            async def register(self, **kw):
                self.calls += 1
                return {"is_new": self.calls == 1}

        class Orders:
            async def save_result(self, *a):
                return {"order_ids": [1, 2]}

            async def save_group_result(self, *a):
                raise RuntimeError("not committed")

        class Assignments:
            calls = 0

            async def assign(self, *a):
                self.calls += 1
                return {"assigned_now": self.calls == 1}

        async def run():
            m = self.monitor.wrap_messages(Messages(), lambda t: "standard_template")
            await m.register(text="x")
            await m.register(text="x")
            o = self.monitor.wrap_orders(Orders())
            await o.save_result(1, [])
            with self.assertRaises(RuntimeError):
                await o.save_group_result(1, [])
            a = self.monitor.wrap_assignments(Assignments())
            await a.assign(1)
            await a.assign(1)

        asyncio.run(run())
        self.assertEqual(
            self.value(
                "incoming_messages_total", {"message_type": "standard_template"}
            ),
            1,
        )
        self.assertEqual(self.value("registered_total", {"scope": "message"}), 2)
        self.assertEqual(self.value("registered_total", {"scope": "group"}), 0)
        self.assertEqual(self.value("persistence_errors_total", {"scope": "group"}), 1)
        self.assertEqual(self.value("assigned_total"), 1)

    def test_labeled_quality_is_not_generated_automatically(self):
        labels = {
            "message_type": "free_form",
            "extractor": "gigachat",
            "mode": "raw",
            "split": "reviewed_live",
        }
        self.assertIsNone(self.value("reviewed_entity_f1", labels))
        self.monitor.publish_reviewed_quality(
            kind="free_form",
            extractor="gigachat",
            mode="raw",
            split="reviewed_live",
            f1=0.8,
            examples=20,
        )
        self.assertEqual(self.value("reviewed_entity_f1", labels), 0.8)
        self.assertEqual(self.value("reviewed_examples", labels), 20)


class TrackingTests(unittest.TestCase):
    def test_dedup_and_cost(self):
        report = {
            "selection": {"free_form": {"extractor": "gigachat", "mode": "raw"}},
            "normalized_reference_status": ["provisional"],
            "estimated_cost_rub": 0,
            "cost_unknown_examples": 5,
            "metrics": {
                "raw": {},
                "normalized": {
                    "free_form": {"entity_micro": {"f1": 0.7, "precision": None}}
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("baseline/free_form/raw", "evaluation/abc"):
                folder = root / name
                folder.mkdir(parents=True)
                (folder / "summary.json").write_text(
                    json.dumps(report), encoding="utf-8"
                )
            runs = list(collect_reports(root))
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].params["method"], "baseline")
            self.assertEqual(runs[0].metrics["normalized.entity_micro.f1"], 0.7)
            self.assertNotIn("normalized.entity_micro.precision", runs[0].metrics)
            self.assertIn("run.known_partial_cost_rub", runs[0].metrics)
            self.assertNotIn("run.estimated_cost_rub", runs[0].metrics)

    def test_optimizer_artifact_metadata_no_prompt_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "artifact.json").write_text(
                json.dumps(
                    {
                        "base_sha256": "x",
                        "prompt_sha256": "x",
                        "prompt": "secret_prompt",
                        "demo_count": 0,
                    }
                )
            )
            p = root / "summary.json"
            p.write_text(
                json.dumps(
                    {
                        "settings": {
                            "dataset": "nonstandard_template",
                            "mode": "raw",
                            "optimizer": "gepa",
                        },
                        "metrics": {
                            "normalized": {
                                "nonstandard_template": {"entity_micro": {"f1": 0.92}}
                            }
                        },
                    }
                )
            )
            r = extraction_reports(p, "optimization")[0]
            self.assertFalse(r.params["prompt_changed"])
            self.assertNotIn("secret_prompt", repr(r))

    def test_gliner_reports_not_mixed_with_order_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reports.zip"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr(
                    "config.json",
                    json.dumps({"dataset": "general", "epochs": 3, "seed": 42}),
                )
                for name in ("zero_shot", "fine_tuned"):
                    z.writestr(
                        name + "_metrics.json",
                        json.dumps(
                            {
                                "free_form": {
                                    "entities": {"f1": 0.8},
                                    "relations": {"f1": 0.5},
                                }
                            }
                        ),
                    )
            r = list(gliner_reports(p))
            self.assertEqual(len(r), 2)
            self.assertEqual(r[0].metrics["entities.f1"], 0.8)
            self.assertNotIn("epochs", r[0].params)
            self.assertEqual(r[1].params["epochs"], 3)
            self.assertEqual(r[1].tags["quality_scope"], "entity_relation_only")


if __name__ == "__main__":
    unittest.main()
