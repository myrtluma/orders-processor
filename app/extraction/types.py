from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    completed: bool
    finish_reason: str | None
    response_model: str | None
    usage: dict | None
    estimated_cost_rub: float | None


class ExtractionProvider(Protocol):
    name: str
    model: str

    def generate(
        self, *, prompt: str, input_text: str, schema: dict
    ) -> ProviderResponse: ...


class ExtractionError(ValueError):
    def __init__(self, message: str, metadata: dict):
        super().__init__(message)
        self.metadata = metadata
