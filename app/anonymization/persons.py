from functools import lru_cache


@lru_cache(maxsize=2)
def get_spacy_model(model_name: str):
    import spacy

    return spacy.load(model_name)


@lru_cache(maxsize=1)
def get_natasha_tools():
    from natasha import NewsEmbedding, NewsNERTagger, Segmenter

    segmenter = Segmenter()
    embedding = NewsEmbedding()
    ner_tagger = NewsNERTagger(embedding)

    return segmenter, ner_tagger


def find_person_spans(
    text: str, *, engine: str, model_name: str
) -> list[tuple[int, int]]:
    if engine == "spacy":
        model = get_spacy_model(model_name)
        document = model(text)

        return [
            (entity.start_char, entity.end_char)
            for entity in document.ents
            if entity.label_ == "PER"
        ]

    if engine == "natasha":
        from natasha import Doc

        segmenter, ner_tagger = get_natasha_tools()

        document = Doc(text)
        document.segment(segmenter)

        if not document.tokens:
            return []

        document.tag_ner(ner_tagger)

        return [
            (span.start, span.stop) for span in document.spans if span.type == "PER"
        ]

    raise ValueError(f"Неизвестный инструмент распознавания имен: {engine}")
