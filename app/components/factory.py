from typing import Any

from app.components.interfaces import Anonymizer, Extractor
from app.components.registry import ComponentRegistry
from app.configuration import ConfigurationLoader


class ComponentFactory:

    INTERFACES = {"extractors": Extractor, "anonymizers": Anonymizer}

    def __init__(self, configuration: ConfigurationLoader, registry: ComponentRegistry):

        self.configuration = configuration
        self.registry = registry

    def create(self, category: str, name: str | None) -> Any:

        if name is None:
            return None

        config = self.configuration.get_component(category, name)
        component_type = config.pop("type")

        builder = self.registry.get(category, component_type)
        component = builder(config)

        interface = self.INTERFACES.get(category)

        if interface is not None and not isinstance(component, interface):
            raise TypeError(
                f"Компонент {name} не соответствует " f"интерфейсу {interface.__name__}"
            )

        return component
