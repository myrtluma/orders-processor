"""Shared, deterministic conversion from extracted raw orders to business values.

Does not modify the source order or register it. The caller must pass restored
(original, not anonymized) values and source messages with timestamps.
"""

from datetime import date, datetime, timedelta, time
import calendar
import re
from functools import lru_cache

from app.entities import EntityRegistry
from app.time_utils import to_moscow_datetime


MONTHS = dict(
    zip(
        (
            "января февраля марта апреля мая июня июля августа "
            "сентября октября ноября декабря"
        ).split(),
        range(1, 13),
    )
)
WEEKDAYS = {
    word: i
    for i, words in enumerate(
        (
            "понедельник",
            "вторник",
            "среда среду",
            "четверг",
            "пятница пятницу",
            "суббота субботу",
            "воскресенье",
        )
    )
    for word in words.split()
}
RELATIVE = {
    "позавчера": -2,
    "вчера": -1,
    "сегодня": 0,
    "завтра": 1,
    "послезавтра": 2,
    "после завтра": 2,
}


def clean(value: str) -> str:
    return " ".join(value.split())


def key(value: str) -> str:
    return clean(value).casefold().replace("ё", "е")


# Venue codes encode a region, not a city. Require a numbered code or
# an explicit venue label, rather than matching arbitrary abbreviations.
VENUE_CODE = re.compile(r"(?<!\w)([мm][сcs][кk]|[мm][оo])\s*[-–]?\s*\d+(?!\w)", re.I)
VENUE_LABEL = re.compile(
    r"(?:зал(?:/адрес доставки)?|код зала|площадка)\s*[:=]\s*"
    r"([мm][сcs][кk]|[мm][оo])(?!\w)",
    re.I,
)


def infer_venue_region(order, messages):
    """Fill a missing region from the order's own source messages; never infer city."""
    ids = set(order["source_message_ids"])
    texts = [m["text"] for m in messages if m["id"] in ids]
    regions = {
        ("МО" if len(match.group(1)) == 2 else "Москва")
        for text in texts
        for pattern in (VENUE_CODE, VENUE_LABEL)
        for match in pattern.finditer(text)
    }
    if len(regions) == 1 and not order.get("region"):
        order["region"] = next(iter(regions))
    elif regions and (len(regions) > 1 or order.get("region") not in regions):
        note = "Противоречие региона и кода зала: " + ", ".join(
            sorted(regions | ({order["region"]} if order.get("region") else set()))
        )
        if note not in (order.get("comment") or ""):
            order["comment"] = "; ".join(filter(None, [order.get("comment"), note]))
    return order


def normalize_name(value: str) -> str:
    # No morphological changes to personal names.
    return clean(value).title()


def _parse_valid_phone(candidate):
    import phonenumbers as pn

    try:
        parsed = pn.parse(candidate, None)
    except pn.NumberParseException:
        return None
    return parsed if pn.is_valid_number(parsed) else None


def normalize_phone(value: str) -> str | None:
    if not re.fullmatch(r"\+*[0-9\s().\-–—‑−]+", value.strip()):
        return None
    digits = re.sub(r"[^0-9]", "", value)
    if not digits:
        return None
    explicit_international = value.strip().startswith("+")
    candidates = ["+" + digits] if explicit_international else []
    if not explicit_international or digits.startswith("8") and len(digits) == 11:
        if len(digits) == 11 and digits.startswith(("7", "8")):
            candidates.append("+7" + digits[1:])
        elif len(digits) == 10:
            candidates.append("+7" + digits)
    candidates.append("+" + digits)
    for candidate in dict.fromkeys(candidates):
        parsed = _parse_valid_phone(candidate)
        if parsed is None:
            continue
        # Country code +7 is shared by Russia and Kazakhstan. Both are stored
        # with the national trunk prefix 8 according to the agreed rule.
        if parsed.country_code == 7:
            return "8" + str(parsed.national_number)
        if candidate == "+" + digits:
            return digits
    return digits


def is_valid_normalized_phone(value: str) -> bool:
    if not re.fullmatch(r"[0-9]+", value):
        return False
    if len(value) == 11 and value.startswith("8"):
        domestic = _parse_valid_phone("+7" + value[1:])
        if domestic is not None and domestic.country_code == 7:
            return True
    international = _parse_valid_phone("+" + value)
    return international is not None and international.country_code != 7


def normalize_contacts(order: dict) -> list[str]:
    """Normalize restored lead values, retaining associations and invalid values."""
    notes = []
    leads = []
    for lead in order.get("leads", []):
        name = normalize_name(lead["name"]) if lead.get("name") else None
        phones = []
        for raw in lead.get("phones", []):
            phone = normalize_phone(raw)
            if phone is None:
                notes.append(
                    f"Телефон лида {name}: {raw}" if name else f"Телефон лида: {raw}"
                )
            elif phone not in phones:
                phones.append(phone)
        if name or phones:
            leads.append({"name": name, "phones": phones})
    order["leads"] = leads
    return list(dict.fromkeys(notes))


def normalize_date(value: str, reference: date, *, future: bool) -> str | None:
    text = key(value).rstrip(".")
    day_only = re.fullmatch(r"(\d{1,2})\s+число", text)
    if day_only:
        day = int(day_only[1])
        if not 1 <= day <= 31:
            return None
        for offset in range(13):
            month_index = (
                reference.year * 12
                + reference.month
                - 1
                + (offset if future else -offset)
            )
            year, month = divmod(month_index, 12)
            month += 1
            if day <= calendar.monthrange(year, month)[1]:
                candidate = date(year, month, day)
                if candidate >= reference if future else candidate <= reference:
                    return candidate.isoformat()
        return None
    # Commas between full dates are alternatives, not numeric date separators.
    if re.search(r",\s+", text):
        parts = re.split(r",\s+", text)
        candidates = [normalize_date(part, reference, future=future) for part in parts]
        candidates = [v for v in candidates if v is not None]
        if candidates:
            return min(candidates) if future else max(candidates)
        return None
    if text in RELATIVE:
        result = reference + timedelta(days=RELATIVE[text])
    elif text in WEEKDAYS:
        delta = (
            (WEEKDAYS[text] - reference.weekday()) % 7
            if future
            else -((reference.weekday() - WEEKDAYS[text]) % 7)
        )
        result = reference + timedelta(days=delta)
    else:
        iso = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
        numeric = re.fullmatch(r"(\d{1,2})[./,](\d{1,2})(?:[./,](\d{2}|\d{4}))?", text)
        named = re.fullmatch(
            r"(\d{1,2})\s+([а-я]+)(?:\s+(\d{2}|\d{4})(?:\s*(?:г|года))?)?", text
        )
        # Support a compact range with a shared month, and two complete dates.
        short_range = re.fullmatch(
            r"(\d{1,2})\s*[-–—]\s*(\d{1,2})([./,]\d{1,2}(?:[./,](?:\d{2}|\d{4}))?|\s+"
            r"[а-я]+(?:\s+(?:\d{2}|\d{4}))?)",
            text,
        )
        full_range = re.fullmatch(
            r"(\d{1,2}[./,]\d{1,2}(?:[./,](?:\d{2}|\d{4}))?)\s*[-–—]\s*(\d{1,2}"
            r"[./,]\d{1,2}(?:[./,](?:\d{2}|\d{4}))?)",
            text,
        )
        if short_range or full_range:
            if short_range:
                a, b, suffix = short_range.groups()
                parts = (a + suffix, b + suffix)
            else:
                parts = full_range.groups()
            dates = [normalize_date(part, reference, future=future) for part in parts]
            dates = [v for v in dates if v is not None]
            return (min(dates) if future else max(dates)) if dates else None
        if iso:
            year, month, day = map(int, iso.groups())
            explicit = True
        elif numeric or named:
            day_s, month_s, year_s = (numeric or named).groups()
            day = int(day_s)
            month = int(month_s) if numeric else MONTHS.get(month_s)
            if month is None:
                return None
            explicit = year_s is not None
            year = int(year_s) if explicit else reference.year
            if explicit and len(year_s) == 2:
                year += 2000
        else:
            return None
        try:
            result = date(year, month, day)
            if not explicit and (
                (future and result < reference) or (not future and result > reference)
            ):
                result = date(year + (1 if future else -1), month, day)
        except (ValueError, OverflowError):
            return None
    return (
        result.isoformat()
        if (result >= reference if future else result <= reference)
        else None
    )


def normalize_time(value: str) -> str | None:
    text = clean(value).replace("–", "-").replace("—", "-")
    text = re.sub(r"^(?:примерно|около|~|≈)\s*", "", text, flags=re.I)
    text = re.sub(
        r"\s*(?:\+\s*-|-\s*\+|±)\s*\d+\s*(?:мин(?:ут)?\.?)?$", "", text, flags=re.I
    )
    text = re.sub(r":\.(?=\d{2}\b)", ":", text)
    text = re.sub(r"^(\d{1,2}):(\d{2})-(\d{2})$", r"\1:\2-\1:\3", text)
    # A hyphen followed by 00..59 is sometimes the minute separator. Where
    # both interpretations are possible, prefer a range of whole hours.
    atom = r"\d{1,2}(?:\s*[:.,;]\s*\d{2})?"

    def parse_atom(part):
        m = re.fullmatch(r"(\d{1,2})(?:\s*[:.,;\- ]\s*(\d{2}))?", part.strip())
        if not m:
            return None
        try:
            return time(int(m[1]), int(m[2] or 0)).strftime("%H:%M")
        except ValueError:
            return None

    match = re.fullmatch(rf"({atom})\s*(?:-|до|/|\\|~)\s*({atom})", text)
    if match:
        a, b = match.groups()
        if re.fullmatch(r"\d{1,2}-\d{2}", text) and not 1 <= int(b) <= 23:
            return parse_atom(text)
        values = [parse_atom(a), parse_atom(b)]
        return min(values) if all(values) else None
    # Explicit time pairs written with a colon or space between them.
    match = re.fullmatch(
        r"(\d{1,2}[:.,;\-]\s*\d{2})\s*[: /\\~-]?\s*(\d{1,2}[:.,;\-]\s*\d{2})", text
    )
    if match:
        values = [parse_atom(p) for p in match.groups()]
        return min(values) if all(values) else None
    return parse_atom(text)


def normalize_count(value: str) -> int | None:
    text = key(value)
    text = re.sub(r"^(?:примерно|около|до|от)\s+", "", text)
    pair = re.fullmatch(
        r"(\d+)\s*(?:взрослых|взрослые|взрослый)\s*(?:и|,|\+)\s*(\d+)\s*(?:детей|"
        r"ребенка|ребенок)",
        text,
    )
    if pair:
        total = sum(map(int, pair.groups()))
        return total if total > 0 else None
    match = re.fullmatch(
        r"(\d+)\s*(?:[-–—]\s*(\d+)|\+)?(?:\s*(?:чел\.?|человек|гостей))?", text
    )
    if not match:
        return None
    count = max(int(v) for v in match.groups() if v is not None)
    return count if count > 0 else None


@lru_cache(maxsize=1)
def _lemma_model():
    from app.config import PERSON_MODEL_NAME
    from app.anonymization.persons import get_spacy_model

    return get_spacy_model(PERSON_MODEL_NAME)


def default_lemma(value: str) -> str:
    # Reuse the model already configured by the project.
    return " ".join(
        token.lemma_ for token in _lemma_model()(value) if not token.is_space
    )


class OrderNormalizer:
    def __init__(
        self,
        registry: EntityRegistry,
        *,
        entity_set="new_order",
        lemmatize=default_lemma,
    ):
        self.entities = registry.get_set(entity_set)
        self.lemmatize = lemmatize
        location = self.entities["city"]["normalization_locations"]
        self.cities = {}
        for region, cities in location.items():
            for city, aliases in cities.items():
                for name in (city, *aliases):
                    self.cities[key(name)] = (city, region)
        self.regions = {}
        for canonical, aliases in self.entities["region"][
            "normalization_aliases"
        ].items():
            for name in (canonical, *aliases):
                self.regions[key(name)] = canonical

    def _city(self, value):
        found = self.cities.get(key(value))
        if found is not None:
            return found
        lemma = self.lemmatize(value)
        return self.cities.get(key(lemma))

    def _event(self, value):
        allowed = self.entities["event_type"]["allowed_values"]
        lookup = {key(v): v for v in allowed}
        return lookup.get(key(value)) or lookup.get(key(self.lemmatize(value)))

    @staticmethod
    def _reference(value, source_messages):
        # Exact source occurrence determines the reference date. Do not guess
        # between multiple days if the origin of a relative date is unclear.
        pattern = re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.I)
        matching = [m for m in source_messages if pattern.search(m["text"])]
        dates = set()
        for m in matching or source_messages:
            dt = m["message_datetime"]
            if isinstance(dt, str):
                dt = datetime.fromisoformat(dt)
            dates.add(to_moscow_datetime(dt).date())
        return next(iter(dates)) if len(dates) == 1 else None

    def normalize(self, order: dict, messages: list[dict]) -> dict:
        sources = order["source_message_ids"]
        by_id = {m["id"]: m for m in messages}
        if (
            len(by_id) != len(messages)
            or not sources
            or len(set(sources)) != len(sources)
            or not set(sources) <= by_id.keys()
        ):
            raise ValueError("Некорректные ID исходных сообщений")
        source_messages = [by_id[i] for i in sources]
        result = {
            k: [] if v["type"] == "array" else None for k, v in self.entities.items()
        }
        result["source_message_ids"] = list(sources)
        comment = [order["comment"].strip()] if order.get("comment") else []

        def note(label, value):
            text = f"{label}: {value}"
            # Do not suppress a short value just because it is a substring of an
            # unrelated word or number.
            fragment = re.escape(key(str(value)))
            if not any(
                re.search(r"(?<!\w)" + fragment + r"(?!\w)", key(existing))
                for existing in comment
            ):
                comment.append(text)

        def values(field):
            val = order.get(field)
            if val is None:
                return []
            return val if isinstance(val, list) else [val]

        def single(field, fn, *, preserve=lambda raw, normalized: False, choose=None):
            label = self.entities[field]["title"]
            raw_values = values(field)
            normalized = []
            unresolved = False
            for raw in raw_values:
                if raw is None or not str(raw).strip():
                    continue
                raw = str(raw)
                val = fn(raw)
                if val is None:
                    unresolved = True
                    note(label, raw)
                else:
                    normalized.append(val)
                    if preserve(raw, val):
                        note(label, raw)
            unique = list(dict.fromkeys(normalized))
            if len(unique) == 1 and (not unresolved or choose):
                result[field] = unique[0]
            elif unique:
                if choose:
                    result[field] = choose(unique)
                note(label, ", ".join(map(str, raw_values)))

        result["leads"] = order.get("leads", [])
        for text in normalize_contacts(result):
            if text not in comment:
                comment.append(text)
        event_parts = [
            part.strip()
            for raw in values("event_type")
            for part in raw.split(",")
            if part.strip()
        ]
        if event_parts:
            result["event_type"] = self._event(event_parts[0])
            for raw in event_parts[1:] if result["event_type"] else event_parts:
                note("Тип мероприятия", raw)
        for field in ("event_date", "occasion_date"):

            def parse(raw, f=field):
                reference = self._reference(raw, source_messages)
                return (
                    normalize_date(raw, reference, future=f == "event_date")
                    if reference
                    else None
                )

            single(
                field,
                parse,
                choose=min if field == "event_date" else max,
                preserve=lambda raw, val: bool(re.search(r"\d\s*[-–—]\s*\d|,\s+", raw))
                and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw),
            )
        single(
            "event_time",
            normalize_time,
            preserve=lambda raw, val: bool(
                re.search(r"[-–—/\\~]|\bдо\b|\d:\d{2}:\d", raw)
            ),
        )
        single(
            "guest_count",
            normalize_count,
            preserve=lambda raw, val: not raw.strip().isdigit(),
        )
        single("agent_id", str.strip)
        single("agent_name", normalize_name)
        result["celebrants"] = list(
            dict.fromkeys(normalize_name(v) for v in values("celebrants") if v.strip())
        )
        for raw in values("order_tags"):
            if key(raw) in {"vip", "вип"}:
                if "VIP" not in result["order_tags"]:
                    result["order_tags"].append("VIP")
            else:
                note("Метка заказа", raw)
        cities = []
        unresolved_city = False
        for raw in values("city"):
            found = self._city(raw)
            if found is None:
                unresolved_city = True
                note("Город", raw)
            else:
                cities.append(found)
        cities = list(dict.fromkeys(cities))
        if len(cities) == 1 and not unresolved_city:
            result["city"] = cities[0][0]
        elif cities:
            note("Город", ", ".join(values("city")))
        city_regions = {r for _, r in cities} if not unresolved_city else set()
        explicit = set()
        for raw in values("region"):
            region = self.regions.get(key(raw))
            if region:
                explicit.add(region)
                continue
            scopes = self.entities["region"].get("normalization_scopes", {})
            scope = next((v for k, v in scopes.items() if key(k) == key(raw)), None)
            if scope:
                explicit.add(
                    next(iter(city_regions))
                    if len(city_regions) == 1 and city_regions <= set(scope)
                    else scope[0]
                )
            else:
                note("Регион", raw)
        if len(explicit) == 1:
            result["region"] = next(iter(explicit))
            if city_regions and city_regions != explicit:
                note(
                    "Противоречие региона и города",
                    ", ".join(sorted(explicit | city_regions)),
                )
        elif not explicit and len(city_regions) == 1:
            result["region"] = next(iter(city_regions))
        elif len(explicit) > 1:
            note("Регион", ", ".join(sorted(explicit)))
        result["comment"] = "; ".join(comment) or None
        if len(explicit) <= 1 and len(city_regions) <= 1:
            infer_venue_region(result, source_messages)
        return result
