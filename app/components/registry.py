from collections.abc import Callable
from typing import Any


class ComponentRegistry:

    def __init__(self):
        self._builders = {}

    def register(
        self, category: str, component_type: str, builder: Callable[..., Any]
    ) -> None:

        key = (category, component_type)

        if key in self._builders:
            raise ValueError(f"Компонент уже зарегистрирован: {key}")

        if not callable(builder):
            raise TypeError(f"Некорректная реализация компонента: {key}")

        self._builders[key] = builder

    def get(self, category: str, component_type: str) -> Callable:

        key = (category, component_type)

        if key not in self._builders:
            raise ValueError(f"Реализация не зарегистрирована: {key}")

        return self._builders[key]

    def contains(self, category: str, component_type: str) -> bool:
        return (category, component_type) in self._builders

    def get_registered(self) -> list[tuple[str, str]]:
        return list(self._builders)
