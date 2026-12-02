"""Regression tests for the agreed business rules; no API or database writes."""

import unittest
from datetime import date
from unittest.mock import patch

from app.anonymization.phones import find_phone_candidates
from app.anonymization.pipeline import MessageAnonymizer
from app.entities import EntityRegistry
from app.extraction.normalization import (
    OrderNormalizer,
    normalize_date,
    normalize_time,
    normalize_phone,
    is_valid_normalized_phone,
)
from app.extraction.validation import OrderValidator
from app.extraction.component_setup import create_configured_extractor
from app.extraction.prompt_builder import PromptBuilder
from tests import test_extraction_pipeline as pipeline_tests
from scripts.prepare_normalized import prepare


class AgreedRulesTests(unittest.TestCase):
    def setUp(self):
        self.registry = EntityRegistry()
        self.normalizer = OrderNormalizer(self.registry, lemmatize=lambda value: value)
        self.messages = [
            {"id": 1, "message_datetime": "2026-11-03T10:00:00+03:00", "text": "Банкет"}
        ]

    def normalize(self, **fields):
        return self.normalizer.normalize(
            {"source_message_ids": [1], **fields}, self.messages
        )

    def test_regions(self):
        cases = [
            (["Москва и Московская область"], [], "Москва", None),
            (["Санкт-Петербург и Ленинградская область"], [], "СПБ", None),
            (["Москва и Московская область"], ["Химки"], "МО", "Химки"),
            (["Санкт-Петербург и Ленинградская область"], ["Гатчина"], "ЛО", "Гатчина"),
            ([], ["люберци"], "МО", "Люберцы"),
            ([], ["Казани"], "Другое", "Казань"),
            ([], ["Москва", "Сергиев Посад"], None, None),
        ]
        for region, city, expected_region, expected_city in cases:
            with self.subTest(region=region, city=city):
                order = self.normalize(region=region, city=city)
                self.assertEqual(order["region"], expected_region)
                self.assertEqual(order["city"], expected_city)
        conflict = self.normalize(region=["Москва"], city=["Мытищи"])
        self.assertEqual(conflict["region"], "Москва")
        self.assertIn("Противоречие", conflict["comment"])
        OrderValidator(self.registry).validate(conflict, self.messages)

    def test_venue_region(self):
        for text, expected in [
            ("Зал: MSK46", "Москва"),
            ("мск 457", "Москва"),
            ("msк489", "Москва"),
            ("mo 55", "МО"),
            ("МО124", "МО"),
            ("Зал: mo", "МО"),
            ("мо мнение", None),
            ("MSK46 и mo 55", None),
        ]:
            with self.subTest(text=text):
                self.messages[0]["text"] = text
                order = self.normalize()
                self.assertEqual(order["region"], expected)
                self.assertIsNone(order["city"])
        self.messages[0]["text"] = "MSK46"
        order = self.normalize(city=["Химки"])
        self.assertEqual(order["region"], "МО")
        self.assertIn("Противоречие", order["comment"])
        self.messages.append(
            {
                "id": 2,
                "text": "mo 55",
                "message_datetime": self.messages[0]["message_datetime"],
            }
        )
        self.assertEqual(self.normalize()["region"], "Москва")

    def test_no_phone_markers_skip_api(self):
        case = pipeline_tests.PipelineTests()
        case.setUp()
        for mode in ("raw", "normalized"):
            pipeline = case.pipeline(mode)
            messages = [{**case.messages[0], "text": "Станислав 438"}]
            with patch.object(pipeline.extractor.provider, "generate") as generate:
                result = pipeline.extract_group(messages)
                generate.assert_not_called()
            self.assertEqual(result["orders"], [])
            self.assertEqual(result["metadata"]["skip_reason"], "no_phone_markers")

    def test_dates(self):
        for raw, ref, future, expected in [
            ("5 число", date(2026, 11, 3), True, "2026-11-05"),
            ("5 число", date(2026, 11, 27), True, "2026-12-05"),
            ("31 число", date(2026, 11, 3), True, "2026-12-31"),
            ("5 число", date(2026, 11, 3), False, "2026-10-05"),
            ("3 ноября, 4 ноября", date(2026, 11, 1), True, "2026-11-03"),
            ("01.11.2026, 05.11.2026", date(2026, 11, 3), True, "2026-11-05"),
        ]:
            self.assertEqual(normalize_date(raw, ref, future=future), expected)
        result = self.normalize(event_date=["4 ноября", "5 ноября"])
        self.assertEqual(result["event_date"], "2026-11-04")
        self.assertIn("4 ноября, 5 ноября", result["comment"])

    def test_time_and_comment(self):
        for raw, expected in [
            ("14:00-30", "14:00"),
            ("12:30-15:.30", "12:30"),
            ("13.30+- 30 мин", "13:30"),
        ]:
            self.assertEqual(normalize_time(raw), expected)
        order = self.normalize(
            event_time=["14:00-14:30"], comment="Время: ~14:00-14:30"
        )
        self.assertEqual(order["comment"], "Время: ~14:00-14:30")

    def test_event_type(self):
        self.assertEqual(
            self.normalize(event_type=["кейтеринг"])["event_type"], "Кейтеринг"
        )
        order = self.normalize(event_type=["БАНКЕТ", "Доставка"])
        self.assertEqual(order["event_type"], "Банкет")
        self.assertIn("Доставка", order["comment"])

    @patch("app.extraction.normalization._parse_valid_phone", return_value=None)
    def test_invalid_numbers_are_retained(self, _):
        for raw, expected in [
            ("8912345678", "8912345678"),
            ("+7 (916) 123-45-678", "791612345678"),
            ("++7912345678", "7912345678"),
            ("12345", "12345"),
        ]:
            self.assertEqual(normalize_phone(raw), expected)
            self.assertFalse(is_valid_normalized_phone(expected))
        result = self.normalize(
            leads=[{"name": "анна", "phones": ["8912345678", "+7 (916) 123-45-678"]}]
        )
        self.assertEqual(result["leads"][0]["phones"], ["8912345678", "791612345678"])
        OrderValidator(self.registry).validate(result, self.messages)

    @patch("app.extraction.normalization._parse_valid_phone", return_value=None)
    def test_invalid_phone_through_both_modes(self, _):
        case = pipeline_tests.PipelineTests()
        case.setUp()
        malformed = "8912345678"
        messages = [
            {
                **case.messages[0],
                "text": case.messages[0]["text"].replace(
                    pipeline_tests.PHONE, malformed
                ),
            }
        ]
        with patch("tests.test_extraction_pipeline.PHONE", malformed):
            for mode in ("raw", "normalized"):
                result = case.pipeline(mode).extract_group(messages)
                self.assertTrue(result["is_order"])
                self.assertEqual(result["orders"][0]["leads"][0]["phones"], [malformed])
        pipeline = create_configured_extractor("standard_template")
        result = pipeline.extract_group(
            [
                {
                    "id": 1,
                    "message_datetime": self.messages[0]["message_datetime"],
                    "text": "Заявка с сайта bankety.example\nИмя: Анна\nТелефон: "
                    "8912345678",
                }
            ]
        )
        self.assertTrue(result["is_order"])
        self.assertEqual(result["orders"][0]["leads"][0]["phones"], [malformed])

    @patch("app.extraction.normalization._parse_valid_phone", return_value=None)
    def test_audit_invalid_phone_distinguished_from_missing(self, _):
        record = {
            "example_id": "example:1",
            "messages": self.messages,
            "expected": {
                "orders": [
                    {
                        "source_message_ids": [1],
                        "leads": [{"name": "Анна", "phones": ["8912345678"]}],
                    }
                ]
            },
        }
        normalized, audit = prepare(
            [record], self.normalizer, OrderValidator(self.registry)
        )
        self.assertEqual(len(normalized[0]["expected"]["orders"]), 1)
        self.assertEqual(
            [x["code"] for x in audit[0]["issues"]],
            ["invalid_phone_in_annotated_order"],
        )

    def test_phone_candidates(self):
        for text, expected in [
            ("Телефон заказчика: 12345", "12345"),
            ("Телефон: +7 916 123-45-678", "+7 916 123-45-678"),
            ("+79123456789Анна", "+79123456789"),
            ("Телефон: 8(916)1234567", "8(916)1234567"),
            ("Телефон: 8‑916‑123‑45‑67", "8‑916‑123‑45‑67"),
        ]:
            self.assertIn(expected, [text[a:b] for a, b in find_phone_candidates(text)])
        self.assertEqual(
            find_phone_candidates("Дата 20.11.2026 в 14:30, 30-40 человек, агент 0142"),
            [],
        )

    @patch("app.anonymization.phones.get_phone_recognizer")
    def test_malformed_phone_mask_and_restore(self, recognizer):
        recognizer.return_value.analyze.return_value = []
        anonymizer = MessageAnonymizer(
            anonymize_phones=True,
            anonymize_persons=False,
            phone_region="RU",
            phone_leniency=1,
            person_engine="spacy",
            person_model="unused",
        )
        result = anonymizer.anonymize("Телефон: 8912345678; дата 20.11.2026")
        self.assertEqual(
            result["anonymized_text"], "Телефон: [PHONE_1]; дата 20.11.2026"
        )
        self.assertEqual(result["replacements"], {"[PHONE_1]": "8912345678"})

    def test_prompts(self):
        for mode in ("raw", "normalized"):
            prompt = PromptBuilder(self.registry).build(
                "orders", "new_order", output_mode=mode
            )
            self.assertIn("не отбрасывай такие телефоны", prompt)
            self.assertIn("коды залов mo, msk", prompt.lower())
        builder = PromptBuilder(self.registry)
        raw = builder.build("orders", "new_order", output_mode="raw")
        normalized = builder.build("orders", "new_order", output_mode="normalized")
        for prompt in (raw, normalized):
            self.assertIn("Несколько мероприятий одного заказчика", prompt)
            self.assertIn("1402, 638, 100п", prompt)
            self.assertIn("Не создавай и не изменяй метки", prompt)
            self.assertNotIn("RAW", prompt)
            self.assertNotIn("NORMALIZED", prompt)
        self.assertIn("без нормализации", raw)
        self.assertNotIn("Формат YYYY-MM-DD", raw)
        self.assertNotIn("код зала msk/мск означает Москва", raw)
        self.assertIn("Формат YYYY-MM-DD", normalized)
        self.assertIn("код зала msk/мск означает Москва", normalized)
        self.assertNotIn("БАНКЕТ КЛУБА", normalized)
        self.assertIn("Кейтеринг", normalized)

    def test_message_type_prompts(self):
        builder = PromptBuilder(self.registry)
        for mode in ("raw", "normalized"):
            free = builder.build(
                "orders", "new_order", output_mode=mode, message_type="free_form"
            )
            template = builder.build(
                "orders",
                "new_order",
                output_mode=mode,
                message_type="nonstandard_template",
            )
            self.assertIn("Александр 537", free)
            self.assertNotIn("Александр 537", template)
            self.assertIn("Агент: Александр 638", template)
            self.assertNotIn("Агент: Александр 638", free)
            for prompt in (free, template):
                self.assertIn("Несколько мероприятий одного заказчика", prompt)
                self.assertIn("Не создавай и не изменяй метки", prompt)
                self.assertEqual("без нормализации" in prompt, mode == "raw")


if __name__ == "__main__":
    unittest.main()
