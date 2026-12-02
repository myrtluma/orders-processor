import re
from time import perf_counter

from jsonschema import Draft202012Validator

from app.extraction.schema_builder import SchemaBuilder
from app.templates.detection import RuleClassifier


class StandardTemplateExtractor:
    def __init__(self, registry, entity_set: str, classifier: RuleClassifier):
        self.registry = registry
        self.entity_set = entity_set
        self.classifier = classifier
        self.entities = registry.get_set(entity_set)
        self.validator = Draft202012Validator(
            SchemaBuilder(registry).build(entity_set, output_mode="raw")
        )
        city_def = self.entities["city"]
        names = {
            name
            for cities in city_def["normalization_locations"].values()
            for city, aliases in cities.items()
            for name in (city, *aliases)
        }
        self.city_pattern = re.compile(
            r"(?<!\w)(?:"
            + "|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n)))
            + r")(?!\w)",
            re.I,
        )

    @staticmethod
    def parse_phones(value: str) -> list[str]:
        parts = [part.strip() for part in re.split(r"[,;]", value) if part.strip()]
        return list(
            dict.fromkeys(
                part
                for part in parts
                if re.fullmatch(r"[+\d()\s.\-–—‑−]+", part) and re.search(r"\d", part)
            )
        )

    def extract_group(self, messages: list[dict]) -> dict:
        started = perf_counter()
        if len(messages) != 1:
            raise ValueError("Строгий шаблон должен обрабатываться отдельно")
        message = messages[0]
        text = message["text"]
        kind = self.classifier.standard_format(text)
        if kind is None or self.classifier.classify(text) != "standard_template":
            raise ValueError("Неизвестный строгий шаблон")
        order = {name: None if name == "comment" else [] for name in self.entities}
        order["source_message_ids"] = [message["id"]]
        comment = []
        name = None
        phones = []
        after_end = False
        after_admin = False
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if kind == "website" and line.casefold().startswith("заявка с сайта"):
                continue
            if kind == "request" and line.casefold().startswith("новая заявка от"):
                continue
            if kind == "call" and line.casefold().startswith("проект:"):
                # The project number is additional information.
                comment.append(raw)
                continue
            if line.casefold() == "конец заявки":
                after_end = True
                continue
            if after_end and re.fullmatch(r"(?:id\s*)?[0-9]+[а-яa-z]*", line, re.I):
                order["agent_id"].append(re.sub(r"^id\s*", "", line, flags=re.I))
                after_end = False
                continue
            if after_admin:
                # Website preview is boilerplate, not order data.
                continue
            key, sep, value = line.partition(":")
            key, value = key.strip().casefold(), value.strip()
            if key == "открыть в админке" and kind == "website":
                after_admin = True
                continue
            if kind == "website" and key in {"страница", "создана", "источник формы"}:
                continue
            if sep and not value:
                continue
            if not sep:
                comment.append(raw)
                continue
            parsed = None
            field = None
            unknown = value.casefold() in {
                "—",
                "-",
                "не известно",
                "неизвестно",
                "нет данных",
                "уточняется",
            }
            if (
                key in {"имя", "фио заказчика", "имя заказчика"}
                and kind != "call"
                and not unknown
            ):
                if re.fullmatch(r"[а-яёa-z][а-яёa-z .\-']*|Имя_\d+", value, re.I):
                    name = value
                    continue
            elif (
                key in {"телефон", "номера телефонов", "телефон заказчика"}
                and kind != "call"
                or key == "номер звонящего"
                and kind == "call"
            ):
                numbers = self.parse_phones(value)
                if numbers:
                    phones.extend(numbers)
                    if len(numbers) != len(
                        [p for p in re.split(r"[,;]", value) if p.strip()]
                    ):
                        comment.append(raw)
                    continue
            elif key in {
                "дата",
                "дата мероприятия",
                "дата банкета",
                "дата поминок",
            } or (kind == "request" and re.search(r"\bдата\b", key)):
                if kind != "website" or re.match(r"\d", value):
                    field, parsed = "event_date", (
                        value if re.match(r"\d", value) else None
                    )
            elif key in {"гостей", "количество человек", "количество гостей"}:
                field, parsed = "guest_count", (
                    value
                    if re.fullmatch(
                        r"\d+(?:\s*[-–—]\s*\d+)?(?:\s*(?:чел\.?|человек|гостей))?",
                        value,
                        re.I,
                    )
                    else None
                )
            elif key == "площадка" and not unknown:
                if not re.match(r"^(?:[mм][oо]|[mм][sс][kк])\s*\d", value, re.I):
                    field, parsed = "region", value
            elif key == "город" and not unknown:
                field, parsed = "city", value
            elif kind == "website" and key == "заведение":
                # Explicit locality after "в" only; never derive it from a URL or
                # street.
                venue = value.split("(", 1)[0]
                for match in self.city_pattern.finditer(venue):
                    if re.search(r"\bв\s+$", venue[: match.start()], re.I):
                        order["city"].append(match.group())
                        break
                comment.append(raw)
                continue
            elif key == "ответственный" and kind == "request" and not unknown:
                if re.fullmatch(
                    r"[а-яёa-z][а-яёa-z .\-']*", value, re.I
                ) and value.casefold() not in {"агент", "диспетчер", "нет"}:
                    field, parsed = "agent_name", value
            elif key in {"тип заказа", "тип мероприятия"}:
                field = "event_type"
                parsed = value if not unknown else None
            elif key in {"время", "время мероприятия"}:
                field = "event_time"
                if re.fullmatch(r"\d[\d:.,;\s/–—-]*(?:до\s*\d[\d:.,;\s/–—-]*)?", value):
                    parsed = value
            elif key in {"метка", "метка заказа"} and value.casefold() in {
                "vip",
                "вип",
            }:
                order["order_tags"].append(value)
                continue
            if field and parsed is not None:
                if parsed not in order[field]:
                    order[field].append(parsed)
            elif not (
                unknown
                and key in {"дата", "гостей", "количество гостей", "количество человек"}
            ):
                comment.append(raw)
        if name or phones:
            order["leads"] = [{"name": name, "phones": list(dict.fromkeys(phones))}]
        order["comment"] = "; ".join(comment) or None
        result = {"orders": [order] if phones else []}
        self.validator.validate(result)
        return {
            **result,
            "is_order": bool(phones),
            "metadata": {
                "provider": "python",
                "output_mode": "raw",
                "template": kind,
                "schema_version": self.registry.schema_version,
                "extraction_seconds": perf_counter() - started,
            },
        }
