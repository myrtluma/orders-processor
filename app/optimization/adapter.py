"""DSPy changes only type-specific instructions and optional demonstrations.
All extraction requests use the original SDK provider and JSON schema.
Use exclusively synthetic datasets: DSPy reflection sees examples and gold labels.
"""

from collections import Counter
from copy import deepcopy
import json
import re
import threading

import dspy
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole
from litellm import ModelResponse
from app.anonymization.markers import anonymize_group
from app.extraction.prompt_builder import PROMPTS_DIR


class BudgetExhausted(BaseException):
    """Stop even if a DSPy evaluator catches normal Exceptions."""


class Budget:
    def __init__(self, maximum):
        self.maximum = maximum
        self.calls = Counter()
        self.usage = Counter()
        self.lock = threading.Lock()

    def take(self, kind):
        with self.lock:
            if sum(self.calls.values()) >= self.maximum:
                raise BudgetExhausted(f"Достигнут лимит {self.maximum} запросов")
            self.calls[kind] += 1

    def add_usage(self, usage):
        with self.lock:
            self.usage.update(usage or {})

    def report(self):
        return {
            "limit": self.maximum,
            "calls": dict(self.calls),
            "total_calls": sum(self.calls.values()),
            "usage": dict(self.usage),
        }


class CountedProvider:
    def __init__(self, provider, budget):
        self.provider, self.budget = provider, budget

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def generate(self, **kwargs):
        self.budget.take("extraction")
        response = self.provider.generate(**kwargs)
        self.budget.add_usage(response.usage)
        return response


class ReflectionLM(dspy.LM):
    """DSPy proposer uses same GigaChat credentials/model, free-text SDK calls."""

    def __init__(self, provider, budget):
        super().__init__(
            "gigachat/" + provider.model,
            temperature=0.7,
            max_tokens=3000,
            cache=False,
            num_retries=0,
        )
        self.provider, self.budget = provider, budget

    def forward(self, prompt=None, messages=None, **kwargs):
        self.budget.take("reflection")
        options = {**self.kwargs, **kwargs}
        source = messages or [{"role": "user", "content": prompt}]
        # Optimizer prompts are text; SDK role validation remains active.
        roles = {
            "system": MessagesRole.SYSTEM,
            "user": MessagesRole.USER,
            "assistant": MessagesRole.ASSISTANT,
        }
        request = Chat(
            model=self.provider.model,
            messages=[
                Messages(role=roles[m["role"]], content=m["content"]) for m in source
            ],
            max_tokens=int(options.get("max_tokens", 3000)),
            temperature=max(0.01, float(options.get("temperature", 0.7))),
        )
        with GigaChat(
            credentials=self.provider.credentials,
            scope=self.provider.scope,
            base_url=self.provider.base_url,
            ca_bundle_file=self.provider.ca_bundle_file,
            verify_ssl_certs=True,
            timeout=self.provider.timeout,
        ) as client:
            response = client.chat(request)
        usage, _ = self.provider._read_usage(response.usage)
        self.budget.add_usage(usage)
        if not response.choices or response.choices[0].finish_reason != "stop":
            raise ValueError("Незавершенный ответ оптимизатора GigaChat")
        return ModelResponse(
            model=self.model,
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": response.choices[0].message.content,
                    },
                }
            ],
            usage={
                "prompt_tokens": (usage or {}).get("input_tokens", 0),
                "completion_tokens": (usage or {}).get("output_tokens", 0),
                "total_tokens": (usage or {}).get("total_tokens", 0),
            },
        )

    def __deepcopy__(self, memo):
        # Shared counters also cover optimizer copies.
        return self


def digits(value):
    return re.sub(r"\D", "", value)


def masked_demo(demo, anonymizer):
    messages = demo.get("source_messages")
    orders = demo.get("extracted_orders")
    if not isinstance(messages, list) or not isinstance(orders, list):
        return None
    masked, replacements = anonymize_group(
        {m["id"]: m["text"] for m in messages}, anonymizer.anonymize
    )
    prepared = deepcopy(orders)
    for order in prepared:
        for lead in order.get("leads", []):
            phones = []
            for phone in lead.get("phones", []):

                def comparable(x):
                    d = digits(x)
                    return (
                        "8" + d[-10:]
                        if len(d) == 10 or len(d) == 11 and d[0] in "78"
                        else d
                    )

                marker = next(
                    (
                        k
                        for k, v in replacements.items()
                        if k.startswith("[PHONE_")
                        and comparable(v) == comparable(phone)
                    ),
                    None,
                )
                if marker is None:
                    return None
                phones.append(marker)
            lead["phones"] = phones

    def redact(value):
        if isinstance(value, str):
            for marker, original in sorted(
                replacements.items(), key=lambda p: -len(p[1])
            ):
                value = value.replace(original, marker)
            return value
        if isinstance(value, list):
            return [redact(v) for v in value]
        if isinstance(value, dict):
            return {k: redact(v) for k, v in value.items()}
        return value

    return {
        "input": {
            "messages": [
                {
                    "id": m["id"],
                    "message_datetime": m["message_datetime"],
                    "text": masked[m["id"]],
                }
                for m in messages
            ],
            "available_markers": sorted(replacements),
        },
        "output": {"orders": redact(prepared)},
    }


class OrderAdapter(dspy.ChatAdapter):
    def __init__(self, pipeline, kind):
        super().__init__()
        self.lock = threading.RLock()
        self.pipeline = pipeline
        self.extractor = pipeline.extractor
        self.base_prompt = self.extractor.prompt
        self.original = (
            (PROMPTS_DIR / f"{kind}.txt").read_text(encoding="utf-8-sig").strip()
        )
        if self.base_prompt.count(self.original) != 1:
            raise ValueError("Не удалось однозначно выделить инструкции типа сообщения")

    def render(self, signature, demos):
        prompt = self.base_prompt.replace(
            self.original, signature.instructions.strip(), 1
        )
        examples = [
            d
            for demo in demos
            if (d := masked_demo(demo, self.extractor.anonymizer)) is not None
        ]
        if examples:
            prompt += (
                "\nУчебные примеры. Метки и ID из каждого примера локальны; не копируй "
                "их в текущий ответ.\n" + json.dumps(examples, ensure_ascii=False)
            )
        return prompt

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):
        if set(signature.input_fields) != {"source_messages"}:
            return super().__call__(lm, lm_kwargs, signature, demos, inputs)
        with self.lock:
            return self._extract(signature, demos, inputs)

    def _extract(self, signature, demos, inputs):
        previous = self.extractor.prompt
        self.extractor.prompt = self.render(signature, demos)
        try:
            result = self.pipeline.extract_group(
                deepcopy(inputs["source_messages"]), capture_extracted=True
            )
            return [
                {
                    "extracted_orders": result["extracted_orders"],
                    "normalized_orders": result["orders"],
                    "failed": False,
                }
            ]
        except Exception:
            return [{"extracted_orders": [], "normalized_orders": [], "failed": True}]
        finally:
            self.extractor.prompt = previous


def program(instructions):
    class Orders(dspy.Signature):
        source_messages: list[dict] = dspy.InputField()
        extracted_orders: list[dict] = dspy.OutputField()
        normalized_orders: list[dict] = dspy.OutputField()
        failed: bool = dspy.OutputField()

    return dspy.Predict(Orders.with_instructions(instructions))


def examples(records, reference, mode):
    return [
        dspy.Example(
            source_messages=r["messages"],
            extracted_orders=(
                r["expected"]["orders"]
                if mode == "raw"
                else reference[r["example_id"]]["expected"]["orders"]
            ),
            normalized_orders=reference[r["example_id"]]["expected"]["orders"],
            failed=False,
        ).with_inputs("source_messages")
        for r in records
    ]
