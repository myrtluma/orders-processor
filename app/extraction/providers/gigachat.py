from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

from app.extraction.types import ProviderResponse


class GigaChatProvider:
    name = "gigachat"

    def __init__(
        self,
        *,
        credentials: str,
        scope: str,
        base_url: str,
        model: str,
        ca_bundle_file: str,
        timeout: float,
        max_tokens: int,
        input_price_per_million: float | None,
        output_price_per_million: float | None,
    ):
        if not credentials:
            raise ValueError("Ключ GIGACHAT_CREDENTIALS не найден в .env")

        self.credentials = credentials
        self.scope = scope
        self.base_url = base_url
        self.model = model
        self.ca_bundle_file = ca_bundle_file
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million

    def generate(
        self, *, prompt: str, input_text: str, schema: dict
    ) -> ProviderResponse:
        request = Chat(
            model=self.model,
            messages=[
                Messages(role=MessagesRole.SYSTEM, content=prompt),
                Messages(role=MessagesRole.USER, content=input_text),
            ],
            max_tokens=self.max_tokens,
            response_format={"type": "json_schema", "schema": schema, "strict": True},
        )

        with GigaChat(
            credentials=self.credentials,
            scope=self.scope,
            base_url=self.base_url,
            ca_bundle_file=self.ca_bundle_file,
            verify_ssl_certs=True,
            timeout=self.timeout,
        ) as client:
            response = client.chat(request)

        usage, estimated_cost = self._read_usage(response.usage)

        choice = response.choices[0] if response.choices else None

        return ProviderResponse(
            content=(choice.message.content or "" if choice is not None else ""),
            completed=(choice is not None and choice.finish_reason == "stop"),
            finish_reason=(choice.finish_reason if choice is not None else None),
            response_model=getattr(response, "model", None),
            usage=usage,
            estimated_cost_rub=estimated_cost,
        )

    def _read_usage(self, usage) -> tuple[dict | None, float | None]:
        if usage is None:
            return None, None

        uncached_input = usage.prompt_tokens
        output = usage.completion_tokens
        cached_input = getattr(usage, "precached_prompt_tokens", 0) or 0

        normalized_usage = {
            "input_tokens": uncached_input + cached_input,
            "cached_input_tokens": cached_input,
            "output_tokens": output,
            "total_tokens": uncached_input + cached_input + output,
        }

        estimated_cost = None

        if (
            self.input_price_per_million is not None
            and self.output_price_per_million is not None
        ):
            estimated_cost = (
                uncached_input * self.input_price_per_million
                + output * self.output_price_per_million
            ) / 1_000_000

        return normalized_usage, estimated_cost
