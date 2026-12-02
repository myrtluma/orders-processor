from app.entities import EntityRegistry


class SchemaBuilder:
    def __init__(self, registry: EntityRegistry):
        self.registry = registry

    def build(
        self,
        entity_set: str,
        active_markers: set[str] | None = None,
        *,
        output_mode: str = "normalized",
    ) -> dict:

        active_markers = active_markers or set()
        entities = self.registry.get_output_set(entity_set, output_mode)

        properties = {
            "source_message_ids": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "minItems": 1,
                "uniqueItems": True,
            }
        }

        for name, entity in entities.items():
            properties[name] = self._build_field(entity, active_markers)

        return {
            "type": "object",
            "properties": {
                "orders": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["orders"],
            "additionalProperties": False,
        }

    def _build_field(self, entity: dict, active_markers: set[str]) -> dict:

        entity_type = entity["type"]
        nullable = entity.get("nullable", False)

        schema = {"type": ([entity_type, "null"] if nullable else entity_type)}

        description = entity.get("description") or entity.get("title")

        if description:
            schema["description"] = description

        if "allowed_values" in entity:
            values = list(entity["allowed_values"])

            if nullable and None not in values:
                values.append(None)

            schema["enum"] = values

        for key in ("minimum", "maximum"):
            if key in entity:
                schema[key] = entity[key]

        if entity.get("format") == "date":
            schema["format"] = "date"

        elif entity.get("format") == "time":
            schema["pattern"] = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"

        marker = entity.get("anonymization_marker")

        if entity_type == "string" and marker in active_markers:
            schema["pattern"] = rf"^\[{marker}_[1-9][0-9]*\]$"

        if entity_type == "array":
            schema["items"] = self._build_field(entity["items"], active_markers)

        elif entity_type == "object":
            properties = {
                name: self._build_field(field, active_markers)
                for name, field in entity["properties"].items()
            }

            schema["properties"] = properties
            schema["required"] = list(properties)
            schema["additionalProperties"] = False

        return schema
