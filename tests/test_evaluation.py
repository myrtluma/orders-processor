import unittest
from copy import deepcopy
from types import SimpleNamespace
from scripts.evaluate_extraction import Metrics, evaluate
from scripts.prepare_normalized import prepare, fingerprint


def order(name, phone, source=1):
    return {
        "source_message_ids": [source],
        "leads": [{"name": name, "phones": [phone]}],
        "comment": None,
    }


def example(orders):
    return {
        "example_id": "free_form:context:1",
        "message_type": "free_form",
        "messages": [
            {"id": 1, "text": "test", "message_datetime": "2026-12-01T10:00:00+03:00"}
        ],
        "expected": {"orders": orders},
    }


class EvaluationTests(unittest.TestCase):
    def test_swapped_phones(self):
        expected = order("Анна", "1")
        expected["leads"].append({"name": "Сергей", "phones": ["2"]})
        predicted = deepcopy(expected)
        predicted["leads"][0]["phones"], predicted["leads"][1]["phones"] = ["2"], ["1"]
        m = Metrics()
        m.add([expected], [predicted])
        r = m.report()
        self.assertEqual(r["fields"]["lead_phone"]["f1"], 1)
        self.assertEqual(r["fields"]["lead_links"]["f1"], 0)
        self.assertEqual(r["counts"]["exact_examples"], 0)

    def test_unordered_orders(self):
        a, b = order("Анна", "1"), order("Сергей", "2")
        m = Metrics()
        m.add([a, b], [b, a])
        self.assertEqual(m.report()["counts"]["exact_examples"], 1)

    def test_failed_negative(self):
        m = Metrics()
        m.add([], [], failed=True)
        r = m.report()
        self.assertEqual(r["detection"]["negative_execution_errors"], 1)
        self.assertEqual(r["counts"]["exact_examples"], 0)

    def test_one_call_two_stages(self):
        raw = order("анна", "1")
        normalized = order("Анна", "1")
        r = example([raw])
        calls = []

        def extract(messages, *, capture_extracted):
            calls.append(messages)
            return {
                "extracted_orders": [raw],
                "orders": [normalized],
                "metadata": {"provider": "python"},
            }

        ref = {
            r["example_id"]: {
                **r,
                "expected": {"orders": [normalized]},
                "reference_status": "provisional",
            }
        }
        summary, details = evaluate(
            [r],
            {"free_form": SimpleNamespace(output_mode="raw", extract_group=extract)},
            ref,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            summary["metrics"]["raw"]["all"]["counts"]["exact_examples"], 1
        )
        self.assertEqual(
            summary["metrics"]["normalized"]["all"]["counts"]["exact_examples"], 1
        )

    def test_failed_normalized_preserves_snapshot(self):
        expected = order("Анна", "1")
        r = example([expected])

        def extract(messages, *, capture_extracted):
            error = ValueError("test failure")
            error.extracted_orders = [expected]
            error.metadata = {"failure_stage": "postprocessing"}
            raise error

        ref = {r["example_id"]: {**r, "reference_status": "provisional"}}
        summary, details = evaluate(
            [r],
            {
                "free_form": SimpleNamespace(
                    output_mode="normalized", extract_group=extract
                )
            },
            ref,
        )
        self.assertEqual(details[0]["extracted_orders"], [expected])
        self.assertEqual(details[0]["normalized_predicted"], [])
        self.assertEqual(summary["execution_errors"], 1)
        self.assertEqual(
            summary["metrics"]["normalized"]["all"]["counts"]["predicted_orders"], 0
        )

    def test_reference_preserves_positive(self):
        r = example([order("Анна", "1")])
        before = deepcopy(r)

        def normalize(o, messages):
            o["leads"][0]["phones"] = []
            return o

        records, audit = prepare(
            [r],
            SimpleNamespace(normalize=normalize),
            SimpleNamespace(validate=lambda o, m: None),
        )
        self.assertEqual(r, before)
        self.assertEqual(records[0]["raw_sha256"], fingerprint(r))
        self.assertEqual(len(records[0]["expected"]["orders"]), 1)
        self.assertEqual(
            audit[0]["issues"][0]["code"], "missing_phone_in_annotated_order"
        )


if __name__ == "__main__":
    unittest.main()
