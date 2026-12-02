import tempfile
import unittest
from pathlib import Path
from app.mlops.drift import compare, profile
from app.mlops.feedback import FeedbackStore, reviewed_metrics


class LifecycleTests(unittest.TestCase):
    def test_drift(self):
        a = profile([{"x": "0"}] * 30)
        b = profile([{"x": "1"}] * 30)
        self.assertEqual(compare(a, b)["x"]["status"], "drift")
        self.assertEqual(compare(a, a)["x"]["status"], "stable")
        self.assertEqual(
            compare(a, profile([{"x": "1"}]))["x"]["status"], "insufficient_data"
        )

    def test_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FeedbackStore(Path(tmp) / "feedback.sqlite3")
            identity = {
                "kind": "free_form",
                "extractor": "gliner_relex",
                "mode": "raw",
                "version": "test",
            }
            messages = [{"id": 1, "text": "No order"}]
            result = {"orders": [], "extracted_orders": [], "metadata": {}}
            key = store.capture(identity, messages, result)
            self.assertEqual(key, store.capture(identity, messages, result))
            self.assertEqual(store.pending_count("test"), 1)
            rows = store.export_review()
            rows[0]["review"]["decision"] = "confirm"
            self.assertEqual(
                store.import_review(rows, "tester", validate=lambda *args: None), 1
            )
            self.assertEqual(store.pending_count("test"), 0)
            self.assertEqual(store.latest(reviewed=True)[0]["expected_normalized"], [])
            self.assertEqual(
                reviewed_metrics(store.latest(reviewed=True))["normalized"]["counts"][
                    "total"
                ],
                1,
            )
