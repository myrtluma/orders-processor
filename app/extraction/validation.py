"""Validation of the common normalized order contract (no extraction logic)."""

from datetime import date, datetime
import re
from jsonschema import Draft202012Validator, FormatChecker

from app.extraction.normalization import normalize_name
from app.extraction.schema_builder import SchemaBuilder
from app.time_utils import to_moscow_datetime


class OrderValidator:
    def __init__(self, registry, *, entity_set="new_order"):
        self.entities = registry.get_set(entity_set)
        self.schema_validator = Draft202012Validator(
            SchemaBuilder(registry).build(entity_set), format_checker=FormatChecker()
        )

    @staticmethod
    def reference_dates(order, messages):
        by_id = {m["id"]: m for m in messages}
        if len(by_id) != len(messages):
            raise ValueError("Повторяющиеся ID входных сообщений")
        if not set(order["source_message_ids"]) <= by_id.keys():
            raise ValueError("ID исходного сообщения отсутствует во входных данных")
        references = []
        for i in order["source_message_ids"]:
            dt = by_id[i]["message_datetime"]
            if isinstance(dt, str):
                dt = datetime.fromisoformat(dt)
            references.append(to_moscow_datetime(dt).date())
        return references

    def repair_optional_dates(self, order, messages):
        """Keep a structurally valid order when a model supplies an impossible date."""
        references = self.reference_dates(order, messages)
        issues = []
        for field, invalid in (
            ("event_date", lambda d: d < min(references)),
            ("occasion_date", lambda d: d > max(references)),
        ):
            value = order[field]
            if value and invalid(date.fromisoformat(value)):
                issues.append(
                    {"field": field, "value": value, "reason": "date_direction"}
                )
                order[field] = None
                note = (
                    f'{self.entities[field]["title"]} (некорректное значение модели): '
                    f"{value}"
                )
                order["comment"] = "; ".join(filter(None, [order["comment"], note]))
        return issues

    def validate(self, order: dict, messages: list[dict]) -> None:
        self.schema_validator.validate({"orders": [order]})
        references = self.reference_dates(order, messages)
        # For a context spanning midnight, the exact source of a normalized
        # date is not known here. Reject dates invalid for every source day.
        if order["event_date"] and date.fromisoformat(order["event_date"]) < min(
            references
        ):
            raise ValueError("Дата мероприятия раньше даты исходного сообщения")
        if order["occasion_date"] and date.fromisoformat(order["occasion_date"]) > max(
            references
        ):
            raise ValueError("Дата события позже даты исходного сообщения")
        for lead in order["leads"]:
            if lead["name"] is not None and (
                not lead["name"].strip() or normalize_name(lead["name"]) != lead["name"]
            ):
                raise ValueError("Некорректный формат имени лида")
            if not lead["name"] and not lead["phones"]:
                raise ValueError("Пустой объект лида")
            if len(set(lead["phones"])) != len(lead["phones"]):
                raise ValueError("Повтор телефона внутри одного лида")
            for phone in lead["phones"]:
                if not re.fullmatch(r"[0-9]+", phone):
                    raise ValueError("Некорректный нормализованный телефон")
        for field in ("city", "agent_id", "agent_name"):
            if order[field] is not None and not order[field].strip():
                raise ValueError(f"Пустая строка: {field}")
        if (
            order["agent_name"]
            and normalize_name(order["agent_name"]) != order["agent_name"]
        ):
            raise ValueError("Некорректный формат имени агента")
        if any(
            not name.strip() or normalize_name(name) != name
            for name in order["celebrants"]
        ):
            raise ValueError("Некорректный формат имени виновника торжества")
