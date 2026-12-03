"""PII masking. Presidio (with Indian-banking recognizers) + regex safety net.
Masked text is the ONLY form that reaches the LLM, logs, audit trail, or handoff tickets."""
from __future__ import annotations

import re

_REGEXES = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PAN_CARD", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("AADHAAR_NUMBER", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("CARD_NUMBER", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")),
    ("BANK_ACCOUNT", re.compile(r"\b\d{9,18}\b")),
]
_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "PAN_CARD",
             "AADHAAR_NUMBER", "BANK_ACCOUNT", "IBAN_CODE"]


class PIIMasker:
    def __init__(self, use_presidio: bool = True):
        self._analyzer = None
        self._anonymizer = None
        if use_presidio:
            self._init_presidio()

    def _init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            from presidio_anonymizer import AnonymizerEngine

            nlp = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
            }).create_engine()
            registry = RecognizerRegistry()
            registry.load_predefined_recognizers(nlp_engine=nlp)
            for entity, rx, score in [
                ("PAN_CARD", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", 0.85),
                ("AADHAAR_NUMBER", r"\b\d{4}\s?\d{4}\s?\d{4}\b", 0.6),
                ("BANK_ACCOUNT", r"\b\d{9,18}\b", 0.5),
            ]:
                registry.add_recognizer(PatternRecognizer(
                    supported_entity=entity, patterns=[Pattern(entity.lower(), rx, score)]))
            self._analyzer = AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=["en"])
            self._anonymizer = AnonymizerEngine()
        except Exception as exc:  # pragma: no cover - falls back to regex only
            print(f"[pii] Presidio unavailable ({exc}); using regex masking only")

    def mask(self, text: str) -> str:
        out = text
        if self._analyzer is not None:
            results = self._analyzer.analyze(text=out, language="en", entities=_ENTITIES)
            out = self._anonymizer.anonymize(text=out, analyzer_results=results).text
        for label, rx in _REGEXES:  # safety net: anything Presidio missed
            out = rx.sub(f"<{label}>", out)
        return out
