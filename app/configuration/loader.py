from copy import deepcopy
from pathlib import Path

import yaml

from app.entities import EntityRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigurationLoader:

    PROCESSING_COMPONENTS = {
        "context_collector": "context_collectors",
        "extractor": "extractors",
        "validator": "validators",
        "normalizer": "normalizers",
        "registrar": "registrars",
        "assigner": "assigners",
        "responder": "responders",
    }

    MLOPS_COMPONENTS = {
        "feedback": "feedback_providers",
        "evaluator": "evaluators",
        "drift_detector": "drift_detectors",
        "optimizer": "optimizers",
        "trainer": "trainers",
        "hyperparameter_tuner": "hyperparameter_tuners",
    }

    def __init__(
        self,
        config_dir: Path | str | None = None,
    ):
        self.config_dir = (
            Path(config_dir) if config_dir is not None else PROJECT_ROOT / "configs"
        )

        self.entities = EntityRegistry(self.config_dir)

        self._components = self._load_yaml("components.yaml", "components")

        self._pipelines = self._load_yaml("pipelines.yaml", "pipelines")

        self._routing = self._load_yaml("routing.yaml", "routing")

        self._validate_components()
        self._validate_pipelines()
        self._validate_routing()

    # --------------------------------------------------
    # Загрузка конфигураций
    # --------------------------------------------------

    def _load_yaml(
        self,
        filename: str,
        section: str,
    ) -> dict:

        path = self.config_dir / filename

        if not path.is_file():
            raise FileNotFoundError(f"Конфигурация не найдена: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict):
            raise ValueError(f"Некорректная конфигурация: {filename}")

        result = data.get(section)

        if not isinstance(result, dict):
            raise ValueError(f"Некорректный раздел {section}: {filename}")

        return result

    # --------------------------------------------------
    # Проверка компонентов
    # --------------------------------------------------

    def _validate_components(self) -> None:

        for category, components in self._components.items():

            if not isinstance(components, dict):
                raise ValueError(f"Некорректная категория: {category}")

            for name, config in components.items():

                if not isinstance(config, dict):
                    raise ValueError(f"Некорректный компонент: {name}")

                component_type = config.get("type")

                if not isinstance(component_type, str) or not component_type.strip():
                    raise ValueError(f"Не указан тип компонента: {name}")

        for name, config in self._components.get("extractors", {}).items():

            execution = config.get("execution")
            anonymizer = config.get("anonymizer")

            if execution not in {"local", "external"}:
                raise ValueError(f"Некорректный execution: {name}")

            if execution == "external" and anonymizer is None:
                raise ValueError(f"Внешний extractor {name} требует " f"обезличивания")

            if anonymizer is not None:
                self._validate_reference(
                    "anonymizers",
                    anonymizer,
                    name,
                )

    def _validate_reference(
        self,
        category: str,
        name: str,
        source: str,
    ) -> None:

        if not isinstance(name, str) or name not in self._components.get(category, {}):
            raise ValueError(
                f"{source}: компонент {name} " f"не найден в категории {category}"
            )

    # --------------------------------------------------
    # Проверка процессов
    # --------------------------------------------------

    def _validate_pipelines(self) -> None:

        entity_sets = set(self.entities.get_set_names())

        for name, pipeline in self._pipelines.items():

            if not isinstance(pipeline, dict):
                raise ValueError(f"Некорректный процесс: {name}")

            for flag in ("enabled", "skip"):
                if not isinstance(pipeline.get(flag), bool):
                    raise ValueError(f"{name}: параметр {flag} " f"должен быть boolean")

            if pipeline["skip"]:
                continue

            entity_set = pipeline.get("entity_set")

            if entity_set is not None and entity_set not in entity_sets:
                raise ValueError(
                    f"{name}: неизвестный набор " f"сущностей {entity_set}"
                )

            self._validate_stage(
                pipeline.get("processing", {}),
                self.PROCESSING_COMPONENTS,
                name,
            )

            self._validate_stage(
                pipeline.get("mlops", {}),
                self.MLOPS_COMPONENTS,
                name,
            )

            extractor = pipeline.get("processing", {}).get("extractor")

            if extractor is not None and entity_set is None:
                raise ValueError(
                    f"{name}: для извлечения требуется " f"набор сущностей"
                )

    def _validate_stage(
        self,
        stage: dict,
        categories: dict,
        pipeline_name: str,
    ) -> None:

        if not isinstance(stage, dict):
            raise ValueError(f"Некорректный этап: {pipeline_name}")

        for role, component in stage.items():

            if role not in categories:
                raise ValueError(
                    f"{pipeline_name}: неизвестная " f"роль компонента {role}"
                )

            if component is None:
                continue

            self._validate_reference(
                categories[role],
                component,
                pipeline_name,
            )

    # --------------------------------------------------
    # Проверка маршрутизации
    # --------------------------------------------------

    def _validate_routing(self) -> None:

        classifier = self._routing.get("classifier")

        self._validate_reference(
            "classifiers",
            classifier,
            "routing",
        )

        default = self._routing.get("default_pipeline")

        if default not in self._pipelines:
            raise ValueError(f"Процесс по умолчанию не найден: {default}")

        if not self._pipelines[default]["enabled"]:
            raise ValueError(f"Процесс по умолчанию отключен: {default}")

        routes = self._routing.get("routes")

        if not isinstance(routes, dict):
            raise ValueError("routing.routes должен быть словарем")

        for message_type, pipeline in routes.items():

            if pipeline not in self._pipelines:
                raise ValueError(f"{message_type}: процесс " f"{pipeline} не найден")

    # --------------------------------------------------
    # Получение конфигураций
    # --------------------------------------------------

    def get_component(
        self,
        category: str,
        name: str,
    ) -> dict:

        self._validate_reference(
            category,
            name,
            "get_component",
        )

        return deepcopy(self._components[category][name])

    def get_pipeline(self, name: str) -> dict:

        if name not in self._pipelines:
            raise KeyError(f"Неизвестный процесс: {name}")

        return deepcopy(self._pipelines[name])

    def get_pipeline_names(self) -> list[str]:
        return list(self._pipelines)

    def get_routing(self) -> dict:
        return deepcopy(self._routing)

    # --------------------------------------------------
    # Выбор процесса обработки
    # --------------------------------------------------

    def resolve_pipeline(
        self,
        message_type: str,
    ) -> str:

        default = self._routing["default_pipeline"]

        pipeline_name = self._routing["routes"].get(
            message_type,
            default,
        )

        if not self._pipelines[pipeline_name]["enabled"]:
            return default

        return pipeline_name
