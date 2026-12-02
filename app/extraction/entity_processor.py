import re

from app.anonymization.markers import MARKER_PATTERN, restore_text
from app.entities import EntityRegistry


class EntityProcessor:
    def __init__(self, registry: EntityRegistry):

        self.registry = registry

    @staticmethod
    def _is_empty(value) -> bool:

        if value is None:
            return True

        if isinstance(value, str):
            return not value.strip()

        if isinstance(value, list):
            return not value or all(EntityProcessor._is_empty(item) for item in value)

        if isinstance(value, dict):
            return not value or all(
                EntityProcessor._is_empty(item) for item in value.values()
            )

        return False

    def clean_empty_values(
        self, data: dict, entity_set: str, output_mode: str = "normalized"
    ) -> dict:

        entities = self.registry.get_output_set(entity_set, output_mode)

        return {
            **data,
            "orders": [
                {
                    **order,
                    **{
                        name: self._clean_value(order[name], entity)
                        for name, entity in entities.items()
                        if name in order
                    },
                }
                for order in data["orders"]
            ],
        }

    def _clean_value(self, value, entity: dict):

        if value is None:
            return None

        entity_type = entity["type"]

        if entity_type == "string" and isinstance(value, str):

            if not value.strip() and entity.get("nullable", False):
                return None

            return value

        if entity_type == "array" and isinstance(value, list):

            items = [self._clean_value(item, entity["items"]) for item in value]

            return [item for item in items if not self._is_empty(item)]

        if entity_type == "object" and isinstance(value, dict):

            return {
                name: (
                    self._clean_value(item, entity["properties"][name])
                    if name in entity["properties"]
                    else item
                )
                for name, item in value.items()
            }

        return value

    def process(
        self,
        order: dict,
        entity_set: str,
        source_texts: dict[int, str],
        replacements: dict[str, str],
        active_markers: set[str] | None = None,
        output_mode: str = "normalized",
    ) -> dict:

        active_markers = active_markers or set()

        entities = self.registry.get_output_set(entity_set, output_mode)

        source_ids = order["source_message_ids"]

        if any(message_id not in source_texts for message_id in source_ids):
            raise ValueError("Указано сообщение вне исходной группы")

        available_markers = {
            match.group()
            for message_id in source_ids
            for match in MARKER_PATTERN.finditer(source_texts[message_id])
        }

        result = {
            "source_message_ids": [
                message_id for message_id in source_texts if message_id in source_ids
            ]
        }

        for name, entity in entities.items():

            result[name] = self._process_value(
                order[name], entity, available_markers, replacements, active_markers
            )

        return result

    def _process_value(
        self,
        value,
        entity: dict,
        available_markers: set[str],
        replacements: dict[str, str],
        active_markers: set[str],
    ):

        if value is None:
            return None

        entity_type = entity["type"]

        if entity_type == "array":

            value = [
                self._process_value(
                    item,
                    entity["items"],
                    available_markers,
                    replacements,
                    active_markers,
                )
                for item in value
            ]

        elif entity_type == "object":

            value = {
                name: self._process_value(
                    value[name], field, available_markers, replacements, active_markers
                )
                for name, field in entity["properties"].items()
            }

        elif entity_type == "string":

            marker_type = entity.get("anonymization_marker")

            if marker_type in active_markers:

                self._validate_marker(
                    value, marker_type, available_markers, replacements
                )

            for match in MARKER_PATTERN.finditer(value):

                marker = match.group()

                if marker not in available_markers:
                    raise ValueError(f"Метка отсутствует в сообщениях заказа: {marker}")

                if marker not in replacements:
                    raise ValueError(f"Не найдено исходное значение метки: {marker}")

            value = restore_text(value, replacements)

            for canonical, aliases in entity.get("aliases", {}).items():

                variants = [canonical, *aliases]

                if value.casefold() in [item.casefold() for item in variants]:

                    value = canonical
                    break

        return self._clean_value(value, entity)

    @staticmethod
    def _validate_marker(
        value: str,
        marker_type: str,
        available_markers: set[str],
        replacements: dict[str, str],
    ) -> None:

        pattern = rf"\[{re.escape(marker_type)}_[1-9][0-9]*\]"

        if not re.fullmatch(pattern, value):
            raise ValueError(f"Ожидалась метка типа {marker_type}")

        if value not in available_markers:
            raise ValueError(f"Метка отсутствует в сообщениях заказа: {value}")

        if value not in replacements:
            raise ValueError(f"Не найдено исходное значение метки: {value}")
