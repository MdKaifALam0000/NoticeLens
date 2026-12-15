"""End-to-end NLP processing pipeline orchestrating all NoticeLens extractors."""

from datetime import date, datetime
from pathlib import Path
import time
from typing import Any

from src.action_extractor import extract_actions, extract_required_documents
from src.classifier import load_model, predict_category
from src.config import LOW_CONFIDENCE_THRESHOLD, MODEL_PATH, SPACY_MODEL_NAME
from src.deadline_extractor import extract_deadlines_and_events
from src.eligibility_extractor import extract_eligibility_with_warnings
from src.entity_extractor import extract_entities
from src.link_extractor import extract_links
from src.preprocessing import preprocess_text
from src.utils import (
    check_language_support,
    deduplicate_preserve_order,
    load_spacy_model,
    validate_notice_text,
)


class NoticeAnalyzer:
    """Reusable NLP analyzer loading classifier and spaCy models once per instance."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        spacy_model_name: str = SPACY_MODEL_NAME,
        confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.spacy_model_name = spacy_model_name
        self.confidence_threshold = confidence_threshold
        self.classifier = load_model(self.model_path)
        self.nlp = load_spacy_model(self.spacy_model_name)

    def analyze(
        self,
        notice_text: str,
        reference_date: datetime | date | str | None = None,
    ) -> dict[str, Any]:
        """Validate, classify, and extract structured fields from an academic notice."""
        start_time = time.perf_counter()

        # 1. Input Validation
        raw_text = validate_notice_text(notice_text)
        warnings: list[str] = check_language_support(raw_text)

        # 2. Text Preprocessing (only for TF-IDF classification)
        processed_text = preprocess_text(raw_text)

        # 3 & 4. TF-IDF Feature Extraction & Classification
        classification = predict_category(
            raw_text,
            model=self.classifier,
            confidence_threshold=self.confidence_threshold,
            preprocessed_text=processed_text,
        )
        if classification.get("warning"):
            warnings.append(str(classification["warning"]))

        # 5. Named Entity Recognition (on original text)
        entities = extract_entities(raw_text, nlp=self.nlp)

        # 6. Deadline and Event Extraction (on original text)
        temporal_result = extract_deadlines_and_events(
            raw_text,
            reference_date=reference_date,
            nlp=self.nlp,
        )
        warnings.extend(temporal_result.get("warnings", []))

        # 7. Eligibility Extraction (on original text)
        eligibility, eligibility_warnings = extract_eligibility_with_warnings(raw_text)
        warnings.extend(eligibility_warnings)

        # 8. Action & Document Extraction (on original text)
        required_actions = extract_actions(raw_text, nlp=self.nlp)
        required_documents = extract_required_documents(raw_text)

        # 9. Link & Email Extraction (on original text)
        link_info = extract_links(raw_text)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "category": classification["category"],
            "confidence": classification["confidence"],
            "entities": entities,
            "deadlines": temporal_result["deadlines"],
            "event_dates": temporal_result["event_dates"],
            "eligibility": eligibility,
            "required_actions": required_actions,
            "required_documents": required_documents,
            "links": link_info["links"],
            "email_addresses": link_info["email_addresses"],
            "warnings": deduplicate_preserve_order(warnings),
            "processing_time_ms": elapsed_ms,
        }
