from app import config
from app.anonymization.pipeline import MessageAnonymizer
from app.components import ComponentFactory, ComponentRegistry
from app.configuration import ConfigurationLoader
from app.components.interfaces import Extractor
from app.templates.detection import create_classifier
from app.templates.extractor import StandardTemplateExtractor
from app.extraction import config as extraction_config
from app.extraction.configured_extractor import ConfiguredExtractor
from app.extraction.normalization import OrderNormalizer
from app.extraction.validation import OrderValidator
from app.extraction.pipeline import ExtractionPipeline


def create_configured_extractor(
    pipeline_name: str,
    *,
    capture_raw_response: bool = False,
    extractor_name: str | None = None,
    output_mode: str | None = None,
    use_approved_prompt: bool = True,
    model_path=None,
) -> Extractor:

    configuration = ConfigurationLoader()
    registry = ComponentRegistry()
    factory = ComponentFactory(configuration, registry)

    pipeline = configuration.get_pipeline(pipeline_name)

    if not pipeline["enabled"] or pipeline["skip"]:
        raise ValueError(f"Процесс недоступен: {pipeline_name}")

    name = extractor_name or pipeline["processing"]["extractor"]
    settings = configuration.get_component("extractors", name)
    if model_path is not None and settings["type"] != "gliner_relex":
        raise ValueError("model_path применим только к GLiNER-Relex")
    if (
        settings["type"] == "gigachat"
        and use_approved_prompt
        and output_mode is None
        and pipeline_name in {"nonstandard_template", "free_form"}
    ):
        from app.optimization.registry import ACTIVE
        import json

        if ACTIVE.exists():
            selected = json.loads(ACTIVE.read_text(encoding="utf-8")).get(pipeline_name)
            if selected:
                output_mode = selected["mode"]

    entity_set = pipeline["entity_set"]

    def build_anonymizer(settings: dict):
        return MessageAnonymizer(
            anonymize_phones=config.ANONYMIZE_PHONES,
            anonymize_persons=config.ANONYMIZE_PERSONS,
            phone_region=config.PHONE_DEFAULT_REGION,
            phone_leniency=config.PHONE_LENIENCY,
            person_engine=config.PERSON_ENGINE,
            person_model=config.PERSON_MODEL_NAME,
        )

    def build_gigachat(settings: dict):
        from app.extraction.providers.gigachat import GigaChatProvider

        anonymizer = factory.create("anonymizers", settings.get("anonymizer"))

        if anonymizer is None:
            raise ValueError("Для GigaChat необходимо обезличивание")

        if not anonymizer.anonymize_phones:
            raise ValueError("Обезличивание телефонов отключено")

        provider = GigaChatProvider(
            credentials=extraction_config.GIGACHAT_CREDENTIALS,
            scope=extraction_config.GIGACHAT_SCOPE,
            base_url=extraction_config.GIGACHAT_BASE_URL,
            model=extraction_config.GIGACHAT_MODEL,
            ca_bundle_file=extraction_config.GIGACHAT_CA_BUNDLE_FILE,
            timeout=extraction_config.GIGACHAT_TIMEOUT,
            max_tokens=extraction_config.GIGACHAT_MAX_TOKENS,
            input_price_per_million=(
                extraction_config.GIGACHAT_INPUT_PRICE_PER_MILLION
            ),
            output_price_per_million=(
                extraction_config.GIGACHAT_OUTPUT_PRICE_PER_MILLION
            ),
        )

        extractor = ConfiguredExtractor(
            provider=provider,
            registry=configuration.entities,
            prompt_name=settings["prompt"],
            entity_set=entity_set,
            anonymizer=anonymizer,
            capture_raw_response=capture_raw_response,
            output_mode=output_mode or settings.get("output_mode", "normalized"),
            message_type=pipeline_name,
        )
        if use_approved_prompt:
            from app.optimization.registry import apply_active

            apply_active(extractor, pipeline_name, extractor.output_mode)
        return extractor

    registry.register("anonymizers", "presidio", build_anonymizer)

    registry.register("extractors", "gigachat", build_gigachat)

    registry.register(
        "extractors",
        "python",
        lambda settings: StandardTemplateExtractor(
            configuration.entities, entity_set, create_classifier(configuration)
        ),
    )

    def build_gliner(settings):
        from app.extraction.gliner_relex import GLiNERRelexExtractor
        from app.mlops.versions import resolved_model_path

        return GLiNERRelexExtractor(
            model_path=(
                model_path
                if model_path is not None
                else resolved_model_path(pipeline_name, settings["model_path"])
            ),
            device=settings.get("device", "cpu"),
            threshold=settings.get("threshold", 0.5),
            relation_threshold=settings.get("relation_threshold", 0.5),
            capture_raw_response=capture_raw_response,
        )

    registry.register("extractors", "gliner_relex", build_gliner)
    registry.register(
        "normalizers",
        "entity_rules",
        lambda settings: OrderNormalizer(configuration.entities, entity_set=entity_set),
    )
    registry.register(
        "validators",
        "entity_schema",
        lambda settings: OrderValidator(configuration.entities, entity_set=entity_set),
    )
    processing = pipeline["processing"]
    mode = output_mode or settings.get("output_mode", "normalized")
    if mode not in {"raw", "normalized"}:
        raise ValueError("Неизвестный режим извлечения")
    if settings["type"] in {"python", "gliner_relex"} and mode != "raw":
        raise ValueError("Локальный экстрактор возвращает RAW")
    return ExtractionPipeline(
        factory.create("extractors", name),
        configuration.entities,
        entity_set,
        output_mode=mode,
        normalizer=(
            factory.create("normalizers", processing.get("normalizer"))
            if mode == "raw"
            else None
        ),
        validator=factory.create("validators", processing.get("validator")),
    )
