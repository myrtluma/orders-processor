import re
from functools import lru_cache


# A conservative fallback for phone-shaped sequences, including malformed
# numbers that a country-specific recognizer rejects. Never cross a newline.
_LABEL = re.compile(
    r"(?im)\b(?:тел(?:ефон(?:ы|а|ов)?)?\.?|номера?\s+телефон(?:а|ов)?|номер\s+"
    r"звонящего|phone|контактный\s+номер)\s*(?:заказчика|заказч\.?|зак\.?|лида|клиента|"
    r"агента|диспетчера)?\s*[:=]*\s*[\u202a-\u202e]*\s*(?=\+*\(?[0-9])"
)
# Horizontal separators only. Dots are allowed in explicitly labelled values.
_NUMBER = re.compile(r"\+*\(?[0-9](?:[0-9() \t\u00a0\u202f.\-–—‑−]*[0-9])?\)?")
_SHAPED = re.compile(
    r"(?<![0-9])(?:\+?[0-9]{9,18}|\+?[0-9]{1,3}[ \t\u00a0\u202f\-–—‑−]*\([0-9]{2,5}\)[ "
    r"\t\u00a0\u202f\-–—‑−]*[0-9]{2,8}(?:[ \t\u00a0\u202f\-–—‑−]+[0-9]{2,5}){0,3}|\+?"
    r"[0-9]{1,7}(?:[ \t\u00a0\u202f\-–—‑−]+[0-9]{2,7}){1,5})(?![0-9])"
)


def find_phone_candidates(text: str) -> list[tuple[int, int]]:
    spans = []
    for match in _SHAPED.finditer(text):
        value = match.group()
        count = len(re.sub(r"[^0-9]", "", value))
        if count >= 9:
            spans.append(match.span())
    for label in _LABEL.finditer(text):
        position = label.end()
        while match := _NUMBER.match(text, position):
            value = match.group()
            if re.fullmatch(r"\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?", value):
                break
            if re.search(r"[0-9]", value):
                spans.append(match.span())
            separator = re.match(
                r"[ \t]*[,;/][ \t]*(?=\+?\(?[0-9])", text[match.end() :]
            )
            if not separator:
                break
            position = match.end() + separator.end()
    return sorted(set(spans))


@lru_cache(maxsize=8)
def get_phone_recognizer(region: str, leniency: int):
    from presidio_analyzer.predefined_recognizers import PhoneRecognizer

    return PhoneRecognizer(
        supported_regions=[region], supported_language="ru", leniency=leniency
    )


def find_phone_spans(text: str, *, region: str, leniency: int) -> list[tuple[int, int]]:
    recognizer = get_phone_recognizer(region, leniency)
    results = recognizer.analyze(text=text, entities=["PHONE_NUMBER"])
    spans = find_phone_candidates(text) + [
        (result.start, result.end) for result in results
    ]
    # Cover the full span when one recognizer detects only part of a number.
    merged = []
    for start, end in sorted(set(spans)):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged
