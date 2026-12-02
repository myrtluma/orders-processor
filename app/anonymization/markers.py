import re
from collections.abc import Callable


MARKER_PATTERN = re.compile(r"\[(?:PHONE|PERSON)_\d+\]")


def replace_spans(text: str, spans: list[tuple[int, int]], entity_type: str) -> dict:
    if entity_type not in {"PHONE", "PERSON"}:
        raise ValueError(f"Неизвестный тип сущности: {entity_type}")

    protected_spans = [
        (match.start(), match.end()) for match in MARKER_PATTERN.finditer(text)
    ]

    replacements = {}
    value_to_marker = {}
    parts = []
    position = 0
    marker_number = 1

    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        if not 0 <= start < end <= len(text):
            raise ValueError("Некорректные границы найденного фрагмента")

        if start < position:
            continue

        if any(
            start < protected_end and end > protected_start
            for protected_start, protected_end in protected_spans
        ):
            continue

        original = text[start:end]

        if original not in value_to_marker:
            marker = f"[{entity_type}_{marker_number}]"

            while marker in text:
                marker_number += 1
                marker = f"[{entity_type}_{marker_number}]"

            value_to_marker[original] = marker
            replacements[marker] = original
            marker_number += 1

        parts.append(text[position:start])
        parts.append(value_to_marker[original])
        position = end

    parts.append(text[position:])

    return {"anonymized_text": "".join(parts), "replacements": replacements}


def anonymize_group(
    texts: dict[int, str], anonymize: Callable[[str], dict]
) -> tuple[dict[int, str], dict[str, str]]:
    reserved = {
        match.group()
        for text in texts.values()
        for match in MARKER_PATTERN.finditer(text)
    }

    next_number = {"PHONE": 1, "PERSON": 1}
    value_to_marker = {}
    replacements = {}
    anonymized_texts = {}

    for message_id, text in texts.items():
        result = anonymize(text)
        local_to_group = {}

        for local_marker, original in result["replacements"].items():
            entity_type = local_marker[1:].split("_", 1)[0]
            key = (entity_type, original)

            if key not in value_to_marker:
                number = next_number[entity_type]
                marker = f"[{entity_type}_{number}]"

                while marker in reserved:
                    number += 1
                    marker = f"[{entity_type}_{number}]"

                next_number[entity_type] = number + 1
                value_to_marker[key] = marker
                replacements[marker] = original

            local_to_group[local_marker] = value_to_marker[key]

        anonymized_texts[message_id] = MARKER_PATTERN.sub(
            lambda match: local_to_group.get(match.group(), match.group()),
            result["anonymized_text"],
        )

    return anonymized_texts, replacements


def restore_text(text: str, replacements: dict[str, str]) -> str:
    def replace_match(match: re.Match) -> str:
        marker = match.group()

        if marker not in replacements:
            raise ValueError(f"Нет исходного значения для метки {marker}")

        return replacements[marker]

    return MARKER_PATTERN.sub(replace_match, text)
