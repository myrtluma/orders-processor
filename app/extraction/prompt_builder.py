from pathlib import Path

from app.entities import EntityRegistry


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class PromptBuilder:
    def __init__(self, registry: EntityRegistry):
        self.registry = registry

    def build(
        self,
        prompt_name: str,
        entity_set: str,
        *,
        output_mode: str = "normalized",
        message_type: str | None = None,
    ) -> str:
        path = PROMPTS_DIR / f"{prompt_name}.txt"

        if not path.is_file():
            raise FileNotFoundError(f"Промпт не найден: {path}")

        base_prompt = path.read_text(encoding="utf-8-sig").strip()
        entities = self.registry.get_output_set(entity_set, output_mode)

        mode_path = PROMPTS_DIR / f"{output_mode}.txt"
        mode_prompt = mode_path.read_text(encoding="utf-8-sig").strip()
        sections = [base_prompt]
        if message_type in {"nonstandard_template", "free_form"}:
            type_path = PROMPTS_DIR / f"{message_type}.txt"
            sections.append(type_path.read_text(encoding="utf-8-sig").strip())
        sections.extend([mode_prompt, "\nДля каждого заказа укажи:"])

        for name, entity in entities.items():
            sections.extend(self._describe_field(name, entity))

        sections.append("\nОбщие требования:")

        sections.extend(f"- {rule}" for rule in self.registry.get_common_rules())

        return "\n".join(sections)

    def _describe_field(self, name: str, entity: dict) -> list[str]:
        description = entity.get("description") or entity.get("title")
        lines = []

        if description:
            lines.append(f"- {name}: {description}")

        if "allowed_values" in entity:
            values = ", ".join(map(str, entity["allowed_values"]))
            lines.append(f"  Допустимые значения: {values}.")

        for rule in entity.get("rules", []):
            lines.append(f"  {rule}")

        for value, aliases in entity.get("aliases", {}).items():
            lines.append(f"  {', '.join(aliases)} → {value}.")

        if entity["type"] == "array":
            lines.extend(self._describe_field(f"{name}[]", entity["items"]))

        elif entity["type"] == "object":
            for field_name, field in entity["properties"].items():
                lines.extend(self._describe_field(f"{name}.{field_name}", field))

        return lines
