"""Run: python -m unittest tests.test_normalization -v"""

import importlib.util
import unittest
from datetime import date
from copy import deepcopy

from app.entities import EntityRegistry
from app.extraction.normalization import (
    OrderNormalizer,
    normalize_name,
    normalize_date,
    normalize_time,
    normalize_count,
    normalize_phone,
    is_valid_normalized_phone,
)
from app.extraction.validation import OrderValidator


class NormalizationTests(unittest.TestCase):
    def test_names(self):
        for raw, expected in [
            ("  иванов   иван иванович ", "Иванов Иван Иванович"),
            ("Иванова Ивана", "Иванова Ивана"),
            ("анна-мария", "Анна-Мария"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_name(raw), expected)

    def test_dates(self):
        reference = date(2026, 12, 30)
        for raw, future, expected in [
            ("2 января", True, "2027-01-02"),
            ("2.01.", True, "2027-01-02"),
            ("02/01", True, "2027-01-02"),
            ("2.01.27", True, "2027-01-02"),
            ("2026-12-29", True, None),
            ("29.12", True, "2027-12-29"),
            ("30.12", True, "2026-12-30"),
            ("31.12", False, "2025-12-31"),
            ("2 января", False, "2026-01-02"),
            ("2.01.2027", False, None),
            ("послезавтра", True, "2027-01-01"),
            ("вчера", True, None),
            ("завтра", False, None),
            ("вчера", False, "2026-12-29"),
            ("сегодня", False, "2026-12-30"),
            ("31 ноября", True, None),
            ("в ноябре", True, None),
            ("18 число", True, "2027-01-18"),
            ("2-3 января", True, "2027-01-02"),
            ("2.01-3.01", True, "2027-01-02"),
            ("четверг", True, "2026-12-31"),
        ]:
            with self.subTest(raw=raw, future=future):
                self.assertEqual(
                    normalize_date(raw, reference, future=future), expected
                )

    def test_times(self):
        for raw, expected in [
            ("9", "09:00"),
            ("9-10", "09:00"),
            ("9-10.00", "09:00"),
            ("9.30-10", "09:30"),
            ("9 до 10", "09:00"),
            ("13:00:13:30", "13:00"),
            ("14-00", "14:00"),
            ("13-30", "13:30"),
            ("13 30", "13:30"),
            ("14:00-13:00", "13:00"),
            ("25:00", None),
            ("14:75", None),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_time(raw), expected)

    def test_guests(self):
        for raw, expected in [
            ("30-40", 40),
            ("примерно 40", 40),
            ("10 взрослых и 5 детей", 15),
            ("0", None),
            ("неизвестно", None),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_count(raw), expected)

    def test_full_order_without_phones(self):
        registry = EntityRegistry()
        normalizer = OrderNormalizer(registry, lemmatize=lambda value: value)
        raw = {
            "source_message_ids": [1],
            "leads": [{"name": "анны", "phones": []}],
            "event_date": ["2 января"],
            "occasion_date": ["31.12"],
            "event_time": ["9-10.00"],
            "city": ["Мытищах"],
            "region": ["Москва и Московская область"],
            "event_type": ["банкет"],
            "guest_count": ["30-40"],
            "agent_id": ["0142"],
            "agent_name": ["иванов иван"],
            "celebrants": ["петрова анна"],
            "order_tags": ["вип"],
            "comment": "Свой алкоголь",
        }
        messages = [
            {
                "id": 1,
                "text": "Банкет в Мытищах 2 января, 9-10.00, 30-40 гостей; дата "
                "события 31.12",
                "message_datetime": "2026-12-30T09:00:00+03:00",
            }
        ]
        original = deepcopy(raw)
        result = normalizer.normalize(raw, messages)
        self.assertEqual(raw, original)
        self.assertEqual(result["leads"], [{"name": "Анны", "phones": []}])
        self.assertEqual(result["event_date"], "2027-01-02")
        self.assertEqual(result["occasion_date"], "2025-12-31")
        self.assertEqual(result["event_time"], "09:00")
        self.assertEqual(result["city"], "Мытищи")
        self.assertEqual(result["region"], "МО")
        self.assertEqual(result["guest_count"], 40)
        self.assertEqual(result["agent_id"], "0142")
        self.assertEqual(result["agent_name"], "Иванов Иван")
        self.assertEqual(result["celebrants"], ["Петрова Анна"])
        self.assertEqual(result["order_tags"], ["VIP"])
        self.assertIn("9-10.00", result["comment"])
        self.assertIn("30-40", result["comment"])
        OrderValidator(registry).validate(result, messages)
        result["event_date"] = "2026-12-29"
        with self.assertRaises(ValueError):
            OrderValidator(registry).validate(result, messages)

    def test_unknown_and_conflicting_values(self):
        registry = EntityRegistry()
        normalizer = OrderNormalizer(registry, lemmatize=lambda value: value)
        messages = [
            {
                "id": 1,
                "text": "Незнакомый город, 31 ноября",
                "message_datetime": "2026-12-30T09:00:00+03:00",
            }
        ]
        result = normalizer.normalize(
            {
                "source_message_ids": [1],
                "city": ["Незнакомый город"],
                "event_date": ["31 ноября"],
                "region": ["Москва и Московская область"],
            },
            messages,
        )
        self.assertEqual(result["region"], "Москва")
        self.assertIsNone(result["city"])
        self.assertIsNone(result["event_date"])
        self.assertIn("Незнакомый город", result["comment"])
        self.assertIn("31 ноября", result["comment"])
        OrderValidator(registry).validate(result, messages)

    def test_context_date_reference(self):
        messages = [
            {
                "id": 1,
                "text": "Заявка на банкет",
                "message_datetime": "2026-12-30T23:59:00+03:00",
            },
            {
                "id": 2,
                "text": "завтра",
                "message_datetime": "2026-12-31T00:01:00+03:00",
            },
        ]
        result = OrderNormalizer(
            EntityRegistry(), lemmatize=lambda value: value
        ).normalize({"source_message_ids": [1, 2], "event_date": ["завтра"]}, messages)
        self.assertEqual(result["event_date"], "2027-01-01")

    @unittest.skipUnless(
        importlib.util.find_spec("phonenumbers"), "phonenumbers is not installed"
    )
    def test_phones(self):
        for raw, expected in [
            ("+7 (916) 123-45-67", "89161234567"),
            ("9161234567", "89161234567"),
            ("+7 701 123 45 67", "87011234567"),
            ("+44 20 7946 0958", "442079460958"),
            ("12345", "12345"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_phone(raw), expected)
                self.assertEqual(is_valid_normalized_phone(expected), raw != "12345")


if __name__ == "__main__":
    unittest.main(verbosity=2)
