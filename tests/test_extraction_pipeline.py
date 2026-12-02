"""Offline integration tests: no GigaChat API, no database writes."""

import json
import unittest
from datetime import datetime
from unittest.mock import patch
from types import SimpleNamespace

from app.entities import EntityRegistry
from app.extraction.component_setup import create_configured_extractor
from app.extraction.configured_extractor import ConfiguredExtractor
from app.extraction.types import ProviderResponse
from app.extraction.normalization import OrderNormalizer
from app.extraction.validation import OrderValidator
from app.extraction.pipeline import ExtractionPipeline

PHONE = "+7 (916) 123-45-67"
DATE = datetime.fromisoformat("2026-12-30T09:00:00+03:00")


def parse_test_phone(value):
    # Mock only the boundary with the external phone library, not the pipeline.
    if value == "+79161234567":
        return SimpleNamespace(country_code=7, national_number=9161234567)
    return None


class FakeAnonymizer:
    anonymize_phones = True
    anonymize_persons = False

    def anonymize(self, text):
        return {
            "anonymized_text": text.replace(PHONE, "[PHONE_1]"),
            "replacements": {"[PHONE_1]": PHONE} if PHONE in text else {},
        }


class FakeProvider:
    name = "gigachat"
    model = "offline-test"

    def __init__(self, mode, *, include_phone=True):
        self.mode = mode
        self.include_phone = include_phone

    def generate(self, *, prompt, input_text, schema):
        assert PHONE not in input_text
        payload = json.loads(input_text)
        markers = payload["available_markers"]
        raw = self.mode == "raw"
        order = {
            "source_message_ids": [1],
            "leads": [
                {
                    "name": "анна" if raw else "Анна",
                    "phones": markers if self.include_phone else [],
                }
            ],
            "event_type": ["банкет"] if raw else "Банкет",
            "event_date": ["2 января"] if raw else "2027-01-02",
            "event_time": ["9-10.00"] if raw else "09:00",
            "city": ["Мытищах"] if raw else "Мытищи",
            "region": [] if raw else "МО",
            "guest_count": ["30-40"] if raw else 40,
            "agent_id": ["0142"] if raw else "0142",
            "agent_name": [] if raw else None,
            "celebrants": [],
            "order_tags": [],
            "occasion_date": [] if raw else None,
            "comment": None,
        }
        return ProviderResponse(
            json.dumps({"orders": [order]}, ensure_ascii=False),
            True,
            "stop",
            self.model,
            None,
            None,
        )


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.registry = EntityRegistry()
        self.messages = [
            {
                "id": 1,
                "message_datetime": DATE,
                "text": f"анна {PHONE}, банкет 2 января в Мытищах, 9-10.00, 30-40 "
                "гостей, агент 0142",
            }
        ]

    def pipeline(self, mode, include_phone=True):
        extractor = ConfiguredExtractor(
            FakeProvider(mode, include_phone=include_phone),
            self.registry,
            "orders",
            "new_order",
            anonymizer=FakeAnonymizer(),
            output_mode=mode,
        )
        return ExtractionPipeline(
            extractor,
            self.registry,
            "new_order",
            output_mode=mode,
            normalizer=(
                OrderNormalizer(self.registry, lemmatize=lambda value: value)
                if mode == "raw"
                else None
            ),
            validator=OrderValidator(self.registry),
        )

    @patch(
        "app.extraction.normalization._parse_valid_phone", side_effect=parse_test_phone
    )
    def test_raw_and_normalized(self, _):
        for mode in ("raw", "normalized"):
            with self.subTest(mode=mode):
                pipeline = self.pipeline(mode)
                extracted = pipeline.extractor.extract_group(self.messages)
                self.assertEqual(extracted["orders"][0]["leads"][0]["phones"], [PHONE])
                result = pipeline.extract_group(self.messages)
                self.assertTrue(result["is_order"])
                order = result["orders"][0]
                self.assertEqual(
                    order["leads"], [{"name": "Анна", "phones": ["89161234567"]}]
                )
                self.assertEqual(order["event_date"], "2027-01-02")
                self.assertEqual(order["event_time"], "09:00")
                self.assertEqual(order["guest_count"], 40)
                self.assertEqual(order["region"], "МО")
                self.assertEqual(order["city"], "Мытищи")
                self.assertEqual(order["agent_id"], "0142")

    @patch(
        "app.extraction.normalization._parse_valid_phone", side_effect=parse_test_phone
    )
    def test_venue_region_in_both_modes(self, _):
        for mode in ("raw", "normalized"):
            pipeline = self.pipeline(mode)
            messages = [{**self.messages[0], "text": f"анна {PHONE}, зал MSK46"}]
            original = pipeline.extractor.extract_group(messages)
            original["orders"][0].update(
                city=[] if mode == "raw" else None, region=[] if mode == "raw" else None
            )
            with patch.object(
                pipeline.extractor, "extract_group", return_value=original
            ):
                result = pipeline.extract_group(messages)
            self.assertEqual(result["orders"][0]["region"], "Москва")
            self.assertIsNone(result["orders"][0]["city"])

    @patch(
        "app.extraction.normalization._parse_valid_phone", side_effect=parse_test_phone
    )
    def test_invalid_optional_dates_keep_order(self, _):
        pipeline = self.pipeline("normalized")
        original = pipeline.extractor.extract_group(self.messages)
        original["orders"][0].update(
            event_date="2026-12-29", occasion_date="2027-01-02"
        )
        with patch.object(pipeline.extractor, "extract_group", return_value=original):
            result = pipeline.extract_group(self.messages, capture_extracted=True)
        order = result["orders"][0]
        self.assertIsNone(order["event_date"])
        self.assertIsNone(order["occasion_date"])
        self.assertEqual(order["leads"][0]["phones"], ["89161234567"])
        self.assertIn("2027-01-02", order["comment"])
        self.assertEqual(len(result["metadata"]["repaired_fields"]), 2)
        self.assertEqual(result["extracted_orders"][0]["occasion_date"], "2027-01-02")
        self.assertEqual(original["orders"][0]["occasion_date"], "2027-01-02")

    @patch(
        "app.extraction.normalization._parse_valid_phone", side_effect=parse_test_phone
    )
    def test_invalid_source_still_fails(self, _):
        pipeline = self.pipeline("normalized")
        original = pipeline.extractor.extract_group(self.messages)
        original["orders"][0]["source_message_ids"] = [999]
        with patch.object(pipeline.extractor, "extract_group", return_value=original):
            with self.assertRaises(ValueError) as raised:
                pipeline.extract_group(self.messages, capture_extracted=True)
        self.assertEqual(raised.exception.extracted_orders, original["orders"])
        self.assertEqual(raised.exception.metadata["failure_stage"], "postprocessing")

    def test_no_phone_is_not_order(self):
        for mode in ("raw", "normalized"):
            with self.subTest(mode=mode):
                result = self.pipeline(mode, include_phone=False).extract_group(
                    self.messages
                )
                self.assertFalse(result["is_order"])
                self.assertEqual(result["orders"], [])
                self.assertEqual(
                    result["metadata"]["rejected_orders"][0]["reason"],
                    "missing_lead_phone",
                )

    @patch(
        "app.extraction.normalization._parse_valid_phone", side_effect=parse_test_phone
    )
    def test_standard_factory(self, _):
        text = (
            f"Заявка с сайта bankety.example\nПлощадка: Москва и Московская "
            f"область\nИмя: анна\nТелефон: {PHONE}\nЗаведение: Банкетный зал в "
            f"Мытищах\nДата: 02.01\nГостей: 30-40\nСтраница: "
            f"https://example.test\nОткрыть в админке: https://example.test/admin"
        )
        messages = [{"id": 1, "message_datetime": DATE, "text": text}]
        pipeline = create_configured_extractor("standard_template")
        raw = pipeline.extractor.extract_group(messages)["orders"][0]
        self.assertEqual(raw["city"], ["Мытищах"])
        self.assertEqual(raw["region"], ["Москва и Московская область"])
        self.assertEqual(raw["leads"][0]["phones"], [PHONE])
        result = pipeline.extract_group(messages)["orders"][0]
        self.assertEqual(result["region"], "МО")
        self.assertEqual(result["event_date"], "2027-01-02")
        self.assertNotIn("Страница:", result["comment"])
        self.assertNotIn("Открыть в админке:", result["comment"])


if __name__ == "__main__":
    unittest.main()
