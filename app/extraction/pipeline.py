"""One post-extraction path for all providers; no storage or API calls here."""

from time import perf_counter
from copy import deepcopy

from jsonschema import Draft202012Validator, FormatChecker

from app.extraction.schema_builder import SchemaBuilder
from app.extraction.normalization import (
    normalize_contacts,
    normalize_name,
    infer_venue_region,
)


class ExtractionPipeline:
    def __init__(
        self, extractor, registry, entity_set, *, output_mode, normalizer, validator
    ):
        self.extractor = extractor
        self.registry = registry
        self.output_mode = output_mode
        self.normalizer = normalizer
        self.validator = validator
        self.input_validator = Draft202012Validator(
            SchemaBuilder(registry).build(entity_set, output_mode=output_mode),
            format_checker=FormatChecker(),
        )
        if output_mode == "raw" and normalizer is None:
            raise ValueError("Для RAW необходим нормализатор")
        if validator is None:
            raise ValueError("Необходим общий валидатор")

    def extract_group(self, messages, *, capture_extracted=False):
        extracted = self.extractor.extract_group(messages)
        snapshot = deepcopy(extracted["orders"]) if capture_extracted else None
        started = perf_counter()
        input_validated = False
        try:
            self.input_validator.validate({"orders": extracted["orders"]})
            input_validated = True
            orders = []
            rejected = []
            repaired = []
            for order in extracted["orders"]:
                if self.output_mode == "raw":
                    result = self.normalizer.normalize(order, messages)
                else:
                    # Phone/name markers are restored locally after the LLM call.
                    # Only contact formatting is applied here, not full normalization.
                    result = deepcopy(order)
                    notes = normalize_contacts(result)
                    if result["agent_name"]:
                        result["agent_name"] = normalize_name(result["agent_name"])
                    result["celebrants"] = list(
                        dict.fromkeys(normalize_name(v) for v in result["celebrants"])
                    )
                    if notes:
                        result["comment"] = "; ".join(
                            filter(None, [result["comment"], *notes])
                        )
                if self.output_mode == "normalized":
                    infer_venue_region(result, messages)
                    for issue in self.validator.repair_optional_dates(result, messages):
                        repaired.append(
                            {
                                "source_message_ids": result["source_message_ids"],
                                **issue,
                            }
                        )
                self.validator.validate(result, messages)
                if not any(lead["phones"] for lead in result["leads"]):
                    rejected.append(
                        {
                            "source_message_ids": result["source_message_ids"],
                            "reason": "missing_lead_phone",
                        }
                    )
                    continue
                orders.append(result)
        except Exception as error:
            if capture_extracted:
                error.extracted_orders = snapshot
                error.input_validated = input_validated
                error.metadata = {
                    **extracted.get("metadata", {}),
                    "output_mode": self.output_mode,
                    "postprocessing_seconds": perf_counter() - started,
                    "failure_stage": (
                        "postprocessing" if input_validated else "input_schema"
                    ),
                }
            raise
        metadata = {
            **extracted.get("metadata", {}),
            "output_mode": self.output_mode,
            "postprocessing_seconds": perf_counter() - started,
            "rejected_orders": rejected,
            "repaired_fields": repaired,
        }
        response = {"orders": orders, "is_order": bool(orders), "metadata": metadata}
        if capture_extracted:
            response["extracted_orders"] = snapshot
        return response
