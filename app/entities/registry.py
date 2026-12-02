from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EntityRegistry:

    def __init__(
        self,
        config_dir: Path | str | None = None,
    ):
        self.config_dir = (
            Path(config_dir) if config_dir is not None else PROJECT_ROOT / "configs"
        )

        entity_config = self._load_yaml(self.config_dir / "entities.yaml")

        set_config = self._load_yaml(self.config_dir / "entity_sets.yaml")

        self.schema_version = entity_config["schema_version"]
        self._common_rules = entity_config["common_rules"]
        self._entities = entity_config["entities"]
        self._entity_sets = set_config["entity_sets"]

        self._validate()

    @staticmethod
    def _load_yaml(path: Path) -> dict:
        if not path.is_file():
            raise FileNotFoundError(f"Конфигурация не найдена: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict):
            raise ValueError(f"Некорректная конфигурация: {path}")

        return data

    def _validate(self) -> None:
        if not isinstance(self.schema_version, str):
            raise ValueError("schema_version должен быть строкой")

        if not isinstance(self._common_rules, list):
            raise ValueError("common_rules должен быть списком")

        if not isinstance(self._entities, dict):
            raise ValueError("entities должен быть словарем")

        if not isinstance(self._entity_sets, dict):
            raise ValueError("entity_sets должен быть словарем")

        for name, entity in self._entities.items():
            self._validate_entity(name, entity)

        for set_name, entity_set in self._entity_sets.items():
            if not isinstance(entity_set, dict):
                raise ValueError(f"Некорректный набор: {set_name}")

            names = entity_set.get("entities")

            if not isinstance(names, list) or not names:
                raise ValueError(f"Набор {set_name} не содержит сущностей")

            if not all(isinstance(name, str) for name in names):
                raise ValueError(f"Некорректные имена в наборе {set_name}")

            if len(names) != len(set(names)):
                raise ValueError(f"Дублирование сущностей в наборе {set_name}")

            unknown = set(names) - set(self._entities)

            if unknown:
                raise ValueError(
                    f"Неизвестные сущности в наборе " f"{set_name}: {sorted(unknown)}"
                )

    def _validate_entity(
        self,
        name: str,
        entity: dict,
    ) -> None:
        allowed_types = {
            "string",
            "integer",
            "number",
            "boolean",
            "array",
            "object",
        }

        if not isinstance(entity, dict):
            raise ValueError(f"Некорректное описание сущности: {name}")

        entity_type = entity.get("type")

        if entity_type not in allowed_types:
            raise ValueError(f"Некорректный тип сущности {name}: " f"{entity_type}")

        if entity_type == "array":
            if "items" not in entity:
                raise ValueError(f"Не указан тип элементов списка: {name}")

            self._validate_entity(
                f"{name}.items",
                entity["items"],
            )

        if entity_type == "object":
            properties = entity.get("properties")

            if not isinstance(properties, dict):
                raise ValueError(f"Не указаны свойства объекта: {name}")

            for field_name, field in properties.items():
                self._validate_entity(
                    f"{name}.{field_name}",
                    field,
                )

    def get_common_rules(self) -> list[str]:
        return deepcopy(self._common_rules)

    def get_entity_names(self) -> list[str]:
        return list(self._entities)

    def get_entity(self, name: str) -> dict:
        if name not in self._entities:
            raise KeyError(f"Неизвестная сущность: {name}")

        return deepcopy(self._entities[name])

    def get_set_names(self) -> list[str]:
        return list(self._entity_sets)

    def get_set(self, set_name: str) -> dict:
        if set_name not in self._entity_sets:
            raise KeyError(f"Неизвестный набор сущностей: {set_name}")

        names = self._entity_sets[set_name]["entities"]

        return {name: self.get_entity(name) for name in names}

    def get_output_set(self, set_name: str, output_mode: str = "normalized") -> dict:
        entities = self.get_set(set_name)
        if output_mode == "normalized":
            return entities
        if output_mode != "raw":
            raise ValueError(f"Неизвестный режим: {output_mode}")

        def raw_field(entity):
            result = deepcopy(entity)
            result["rules"] = result.pop("raw_rules", [])
            for field in (
                "allowed_values",
                "minimum",
                "maximum",
                "format",
                "aliases",
                "normalization",
            ):
                result.pop(field, None)
            if result["type"] == "integer":
                result["type"] = "string"
            elif result["type"] == "array":
                result["items"] = raw_field(result["items"])
            elif result["type"] == "object":
                result["properties"] = {
                    k: raw_field(v) for k, v in result["properties"].items()
                }
            return result

        raw = {}
        for name, entity in entities.items():
            field = raw_field(entity)
            if name != "comment" and field["type"] != "array":
                item = {**field, "nullable": False}
                field = {
                    "type": "array",
                    "title": field["title"],
                    "description": field.get("description", field["title"]),
                    "rules": field.get("rules", []),
                    "items": {"type": item["type"]},
                }
            raw[name] = field
        return raw
