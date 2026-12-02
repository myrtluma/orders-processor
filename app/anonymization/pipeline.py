from app.anonymization.markers import replace_spans


class MessageAnonymizer:
    def __init__(
        self,
        *,
        anonymize_phones: bool,
        anonymize_persons: bool,
        phone_region: str,
        phone_leniency: int,
        person_engine: str,
        person_model: str,
    ):
        self.anonymize_phones = anonymize_phones
        self.anonymize_persons = anonymize_persons
        self.phone_region = phone_region
        self.phone_leniency = phone_leniency
        self.person_engine = person_engine
        self.person_model = person_model

    def anonymize(self, text: str) -> dict:
        if not isinstance(text, str):
            raise ValueError("Сообщение должно быть строкой")

        anonymized_text = text
        replacements = {}

        if self.anonymize_phones:
            from app.anonymization.phones import find_phone_spans

            spans = find_phone_spans(
                anonymized_text, region=self.phone_region, leniency=self.phone_leniency
            )

            result = replace_spans(anonymized_text, spans, "PHONE")

            anonymized_text = result["anonymized_text"]
            replacements.update(result["replacements"])

        if self.anonymize_persons:
            from app.anonymization.persons import find_person_spans

            spans = find_person_spans(
                anonymized_text, engine=self.person_engine, model_name=self.person_model
            )

            result = replace_spans(anonymized_text, spans, "PERSON")

            anonymized_text = result["anonymized_text"]
            replacements.update(result["replacements"])

        return {"anonymized_text": anonymized_text, "replacements": replacements}
