import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.anonymization.pipeline import MessageAnonymizer
from app.anonymization.phones import find_phone_candidates
from scripts.evaluate_anonymization import (
    decode_spans,
    evaluate,
    known_reference,
    load_review,
    locate,
    parse_review_spans,
    select_records,
    text_hash,
)


def record(texts, orders=(), *, example_id="free_form:context:1", kind="free_form"):
    return {
        "example_id": example_id,
        "message_type": kind,
        "messages": [{"id": i + 1, "text": text} for i, text in enumerate(texts)],
        "expected": {"orders": list(orders)},
    }


def order(name=None, phones=(), agent=(), celebrants=()):
    return {
        "leads": [{"name": name, "phones": list(phones)}],
        "agent_name": list(agent),
        "celebrants": list(celebrants),
    }


def anonymizer(persons=True):
    return MessageAnonymizer(
        anonymize_phones=True,
        anonymize_persons=persons,
        phone_region="RU",
        phone_leniency=1,
        person_engine="spacy",
        person_model="test",
    )


def person_spans(text, **kwargs):
    return [(s, s + len("Иван")) for s in [text.find("Иван")] if s >= 0]


class AnonymizationEvaluationTests(unittest.TestCase):
    def test_reference_roles_repeats_and_nested_names(self):
        r = record(
            ["Иван Иванов; тел. 8912345678. Анна.", "ИВАН ИВАНОВ, Иван. Олег."],
            [order("Иван", ["8912345678"], ["Анна"], ["Иван Иванов", "Олег"])],
        )
        spans, missing = known_reference(r)
        self.assertEqual(len(spans[1]), 3)
        self.assertEqual(len(spans[2]), 3)
        self.assertFalse(any(missing.values()))

    def test_phone_format_and_word_boundaries(self):
        self.assertEqual(
            locate("тел. +7 (900) 000‑00‑00", "PHONE", "79000000000"),
            {("PHONE", 5, 23)},
        )
        self.assertEqual(locate("Иванов Иван", "PERSON", "Иван"), {("PERSON", 7, 11)})
        self.assertFalse(locate("12345\n67890", "PHONE", "1234567890"))

    def test_unlocated_reference_not_silently_counted_as_miss(self):
        r = record(["нет номера"], [order("Анна", ["12345"])])
        spans, missing = known_reference(r)
        self.assertEqual(spans, {1: set()})
        self.assertEqual(missing, {"PHONE": ["12345"], "PERSON": ["Анна"]})

    def test_decode_and_literal_markers(self):
        original = "Старая [PHONE_1], телефон 12345 и 12345"
        masked = "Старая [PHONE_1], телефон [PHONE_2] и [PHONE_2]"
        starts = [m for m in range(len(original)) if original.startswith("12345", m)]
        self.assertEqual(
            decode_spans(original, masked, {"[PHONE_2]": "12345"}),
            {("PHONE", m, m + 5) for m in starts},
        )
        with self.assertRaises(ValueError):
            decode_spans(original, masked, {"[PHONE_2]": "12346"})

    @patch(
        "app.anonymization.phones.find_phone_spans",
        side_effect=lambda text, **kw: find_phone_candidates(text),
    )
    @patch("app.anonymization.persons.find_person_spans", side_effect=person_spans)
    def test_partial_reference_does_not_invent_precision(self, _person, _phone):
        r = record(
            ["Иван Иванов, Телефон: 8912345678", "Телефон: 8912345678; 89999999999"],
            [order("Иван Иванов", ["8912345678"])],
        )
        report, review = evaluate([r], anonymizer(), collect_review=True)
        g = report["groups"]["all"]
        phone, person = (g["partial_order_reference"][k] for k in ("PHONE", "PERSON"))
        self.assertEqual(phone["reference_spans"], 2)
        self.assertEqual(phone["exact_matches"], 2)
        self.assertEqual(phone["predictions_without_known_overlap"], 1)
        self.assertEqual(phone["full_mask_recall"], 1)
        self.assertNotIn("precision", phone)
        self.assertEqual(person["partially_masked"], 1)
        self.assertEqual(person["full_mask_recall"], 0)
        self.assertEqual(g["restoration_rate"], 1)
        self.assertFalse(review[0]["reviewed"])
        self.assertIn("[PHONE_1]", review[0]["anonymized_text"])
        self.assertIn("[PHONE_1]", review[1]["anonymized_text"])

    @patch(
        "app.anonymization.phones.find_phone_spans",
        side_effect=lambda text, **kw: find_phone_candidates(text),
    )
    @patch("app.anonymization.persons.find_person_spans", side_effect=person_spans)
    def test_complete_reference_scores_actual_false_positives(self, _person, _phone):
        text = "Иван Иванов, Телефон: 8912345678; 89999999999"
        r = record([text], [order("Иван Иванов", ["8912345678"])])
        phone_start = text.index("8912345678")
        reviewed = {
            (r["example_id"], 1): {
                ("PERSON", 0, 11),
                ("PHONE", phone_start, phone_start + 10),
            }
        }
        report, _ = evaluate([r], anonymizer(), reviewed=reviewed)
        scores = report["groups"]["all"]["reviewed_complete_reference"]
        self.assertEqual(scores["PHONE"]["tp"], 1)
        self.assertEqual(scores["PHONE"]["fp"], 1)
        self.assertAlmostEqual(scores["PHONE"]["precision"], 0.5)
        self.assertAlmostEqual(scores["PHONE"]["f1"], 2 / 3)
        self.assertEqual(scores["PERSON"]["fp"], 1)
        self.assertEqual(scores["PERSON"]["fn"], 1)

    @patch("app.anonymization.phones.find_phone_spans", return_value=[])
    def test_disabled_persons_and_failure(self, _phone):
        r = record(["Иван"], [order("Иван")])
        report, _ = evaluate([r], anonymizer(persons=False))
        self.assertIsNone(
            report["groups"]["all"]["partial_order_reference"]["PERSON"]["exact_recall"]
        )
        with patch.object(
            MessageAnonymizer, "anonymize", side_effect=RuntimeError("test")
        ):
            report, _ = evaluate([r], anonymizer(persons=False))
        self.assertEqual(report["groups"]["all"]["counts"]["execution_errors"], 1)
        self.assertEqual(report["groups"]["all"]["counts"]["failed_messages"], 1)
        self.assertIsNone(report["groups"]["all"]["restoration_rate"])

    def test_review_validation_and_deterministic_selection(self):
        r = record(["Иван"], [order("Иван")])
        item = {
            "example_id": r["example_id"],
            "message_id": 1,
            "reviewed": True,
            "text": "Иван",
            "text_sha256": text_hash("Иван"),
            "entities": [{"type": "PERSON", "start": 0, "end": 4, "value": "Иван"}],
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reference.jsonl"
            path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf8")
            self.assertEqual(
                load_review(path, [r]), {(r["example_id"], 1): {("PERSON", 0, 4)}}
            )
            item["text_sha256"] = "wrong"
            path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf8")
            with self.assertRaises(ValueError):
                load_review(path, [r])
        with self.assertRaises(ValueError):
            parse_review_spans([{"type": "PERSON", "start": 0, "end": 99}], "Иван")
        records = [
            record(["Тест"], example_id=f"free_form:context:{i}") for i in range(10)
        ]
        self.assertEqual(
            select_records(records, "all", 3, 42), select_records(records, "all", 3, 42)
        )
        self.assertEqual(len(select_records(records, "all", 3, 42)), 3)


if __name__ == "__main__":
    unittest.main()
