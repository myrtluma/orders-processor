import re

from app.configuration import ConfigurationLoader


def contains(text: str, phrase: str) -> bool:
    pattern = r"\s+".join(re.escape(word) for word in phrase.split())
    return re.search(rf"(?<!\w){pattern}(?!\w)", text, re.IGNORECASE) is not None


class RuleClassifier:
    def __init__(self, settings: dict):
        self.settings = settings

    def standard_format(self, text: str) -> str | None:
        for name, phrases in self.settings["standard"].items():
            if any(contains(text, phrase) for phrase in phrases):
                return name
        return None

    def classify(self, text: str) -> str:
        if any(contains(text, phrase) for phrase in self.settings["ignored"]):
            return "ignored"
        if self.standard_format(text) is not None:
            return "standard_template"
        if contains(text, self.settings["nonstandard_required"]) and any(
            contains(text, phrase) for phrase in self.settings["nonstandard_any"]
        ):
            return "nonstandard_template"
        return "free_form"


def create_classifier(configuration: ConfigurationLoader) -> RuleClassifier:
    settings = configuration.get_component(
        "classifiers", configuration.get_routing()["classifier"]
    )
    return RuleClassifier(settings)
