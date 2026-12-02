import json
from copy import deepcopy
from datetime import datetime
from time import perf_counter

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError

from app.anonymization.markers import MARKER_PATTERN, anonymize_group
from app.components.interfaces import Anonymizer
from app.entities import EntityRegistry
from app.extraction.entity_processor import EntityProcessor
from app.extraction.prompt_builder import PromptBuilder
from app.extraction.schema_builder import SchemaBuilder
from app.extraction.types import ExtractionError, ExtractionProvider
from app.time_utils import to_moscow_datetime


class ConfiguredExtractor:
    def __init__(
        self,
        provider: ExtractionProvider,
        registry: EntityRegistry,
        prompt_name: str,
        entity_set: str,
        anonymizer: Anonymizer | None = None,
        active_markers: set[str] | None = None,
        capture_raw_response: bool = False,
        output_mode: str = "normalized",
        message_type: str | None = None,
    ):

        self.provider = provider
        self.registry = registry
        self.prompt_name = prompt_name
        self.entity_set = entity_set
        self.anonymizer = anonymizer
        self.capture_raw_response = capture_raw_response
        self.output_mode = output_mode

        if active_markers is None:
            active_markers = set()

            if anonymizer is not None:
                if getattr(anonymizer, "anonymize_phones", False):
                    active_markers.add("PHONE")

                if getattr(anonymizer, "anonymize_persons", False):
                    active_markers.add("PERSON")

        self.active_markers = set(active_markers)

        if self.active_markers and anonymizer is None:
            raise ValueError("Активные метки требуют обезличивания")

        if provider.name == "gigachat" and (
            anonymizer is None
            or not getattr(anonymizer, "anonymize_phones", False)
            or "PHONE" not in self.active_markers
        ):
            raise ValueError("Для GigaChat требуется обезличивание телефонов")

        self.prompt = PromptBuilder(registry).build(
            prompt_name, entity_set, output_mode=output_mode, message_type=message_type
        )

        builder = SchemaBuilder(registry)

        self.schema = builder.build(
            entity_set, self.active_markers, output_mode=output_mode
        )

        self.result_schema = builder.build(entity_set, output_mode=output_mode)

        self.entities = registry.get_output_set(entity_set, output_mode)
        self.entity_processor = EntityProcessor(registry)

        self.result_validator = Draft202012Validator(
            self.result_schema, format_checker=FormatChecker()
        )

        if provider.name == "gigachat" and not any(
            self._has_marker(entity, "PHONE") for entity in self.entities.values()
        ):
            raise ValueError(
                "В наборе сущностей отсутствует anonymization_marker: PHONE"
            )

    @classmethod
    def _has_marker(cls, entity: dict, marker: str) -> bool:

        if entity.get("anonymization_marker") == marker:
            return True

        if entity["type"] == "array":
            return cls._has_marker(entity["items"], marker)

        if entity["type"] == "object":
            return any(
                cls._has_marker(field, marker)
                for field in entity["properties"].values()
            )

        return False

    def _bind_markers(self, schema: dict, entity: dict, markers: set[str]) -> None:

        marker_type = entity.get("anonymization_marker")

        if marker_type in self.active_markers:

            if entity["type"] != "string":
                raise ValueError("anonymization_marker должен быть у строкового поля")

            values = sorted(
                marker for marker in markers if marker.startswith(f"[{marker_type}_")
            )

            schema["pattern"] = rf"^\[{marker_type}_[1-9][0-9]*\]$"

            if values:
                if entity.get("nullable", False):
                    values.append(None)

                schema["enum"] = values

        if entity["type"] == "array":
            self._bind_markers(schema["items"], entity["items"], markers)

        elif entity["type"] == "object":
            for name, field in entity["properties"].items():
                self._bind_markers(schema["properties"][name], field, markers)

    def _request_schema(self, markers: set[str]) -> dict:

        schema = deepcopy(self.schema)

        properties = schema["properties"]["orders"]["items"]["properties"]

        for name, entity in self.entities.items():
            self._bind_markers(properties[name], entity, markers)

        return schema

    def extract_group(self, messages: list[dict]) -> dict:

        if not messages:
            raise ValueError("Группа сообщений не должна быть пустой")

        source_texts = {}

        for message in messages:
            message_id = message["id"]
            value = message["text"]

            if type(message_id) is not int or message_id < 1:
                raise ValueError("Некорректный ID сообщения")

            if message_id in source_texts:
                raise ValueError(f"Повторяющийся ID: {message_id}")

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Пустое сообщение: {message_id}")

            source_texts[message_id] = value

        replacements = {}

        if self.anonymizer is not None:
            source_texts, replacements = anonymize_group(
                source_texts, self.anonymizer.anonymize
            )

        markers = {
            match.group()
            for value in source_texts.values()
            for match in MARKER_PATTERN.finditer(value)
        } & set(replacements)

        # With phone anonymization active, a new order must have a real
        # customer phone marker. No markers means no eligible order.
        if "PHONE" in self.active_markers and not any(
            m.startswith("[PHONE_") for m in markers
        ):
            return {
                "orders": [],
                "is_order": False,
                "metadata": {
                    "provider": self.provider.name,
                    "model": self.provider.model,
                    "output_mode": self.output_mode,
                    "prompt_name": self.prompt_name,
                    "schema_version": self.registry.schema_version,
                    "entity_set": self.entity_set,
                    "active_markers": sorted(self.active_markers),
                    "available_markers": sorted(markers),
                    "attempts": [],
                    "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                    "estimated_cost_rub": 0,
                    "extraction_seconds": 0,
                    "skip_reason": "no_phone_markers",
                },
            }

        schema = self._request_schema(markers)

        validator = Draft202012Validator(schema, format_checker=FormatChecker())

        input_messages = [
            {
                "id": message["id"],
                "message_datetime": to_moscow_datetime(
                    datetime.fromisoformat(message["message_datetime"])
                    if isinstance(message["message_datetime"], str)
                    else message["message_datetime"]
                ).isoformat(),
                "text": source_texts[message["id"]],
            }
            for message in messages
        ]

        payload = {"messages": input_messages, "available_markers": sorted(markers)}

        input_text = json.dumps(payload, ensure_ascii=False)

        started = perf_counter()

        metadata = {
            "provider": self.provider.name,
            "output_mode": self.output_mode,
            "model": self.provider.model,
            "prompt_name": self.prompt_name,
            "schema_version": self.registry.schema_version,
            "entity_set": self.entity_set,
            "active_markers": sorted(self.active_markers),
            "available_markers": sorted(markers),
            "attempts": [],
        }

        correction = ""
        usage = {}
        costs = []

        for attempt in range(2):

            response = self.provider.generate(
                prompt=self.prompt + correction, input_text=input_text, schema=schema
            )

            for name, value in (response.usage or {}).items():
                if isinstance(value, (int, float)):
                    usage[name] = usage.get(name, 0) + value

            costs.append(response.estimated_cost_rub)

            metadata.update(
                {
                    "response_model": response.response_model,
                    "usage": usage or None,
                    "estimated_cost_rub": (
                        sum(costs) if all(cost is not None for cost in costs) else None
                    ),
                    "extraction_seconds": perf_counter() - started,
                }
            )

            record = {"attempt": attempt + 1, "finish_reason": response.finish_reason}

            if self.capture_raw_response:
                record["raw_response"] = response.content

            metadata["attempts"].append(record)

            try:
                if not response.completed:
                    raise ValueError("Ответ модели не завершен")

                parsed = json.loads(response.content)

                if (
                    not isinstance(parsed, dict)
                    or not isinstance(parsed.get("orders"), list)
                    or any(not isinstance(order, dict) for order in parsed["orders"])
                ):
                    raise ValueError("Некорректная структура ответа модели")

                parsed = self.entity_processor.clean_empty_values(
                    parsed, self.entity_set, self.output_mode
                )

                validator.validate(parsed)

                orders = [
                    self.entity_processor.process(
                        order,
                        self.entity_set,
                        source_texts,
                        replacements,
                        self.active_markers,
                        self.output_mode,
                    )
                    for order in parsed["orders"]
                ]

                self.result_validator.validate({"orders": orders})

            except (ValueError, ValidationError) as error:

                if isinstance(error, ValidationError):
                    field = ".".join(str(part) for part in error.absolute_path)

                    reason = f"Ответ не соответствует схеме: {field}"

                else:
                    reason = str(error)

                record["status"] = "ERROR"
                record["error"] = reason

                if attempt == 1:
                    raise ExtractionError(reason, metadata) from error

                correction = (
                    "\nПредыдущий ответ не прошел проверку. "
                    "Извлеки данные заново. "
                    "Используй только метки из available_markers "
                    "и только из сообщений соответствующего заказа. "
                    "Не превращай коды агентов в телефоны. "
                    "Если значения нет, используй null "
                    "или пустой массив."
                )

                continue

            record["status"] = "PASS"

            positions = {
                message_id: index for index, message_id in enumerate(source_texts)
            }

            orders.sort(key=lambda order: positions[order["source_message_ids"][0]])

            return {"is_order": bool(orders), "orders": orders, "metadata": metadata}
