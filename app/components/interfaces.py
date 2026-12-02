from typing import Protocol, runtime_checkable


@runtime_checkable
class Extractor(Protocol):

    def extract_group(self, messages: list[dict]) -> dict: ...


@runtime_checkable
class Anonymizer(Protocol):

    def anonymize(self, text: str) -> dict: ...
