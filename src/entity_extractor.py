"""Named Entity Recognition using spaCy supplemented with academic rules."""

import re

from spacy.language import Language

from src.config import ACADEMIC_LOCATION_PATTERNS
from src.utils import deduplicate_preserve_order, load_spacy_model, validate_notice_text

# Tokens commonly mislabeled as ORG by general-domain NER in academic notices
_FALSE_ORG_TOKENS: frozenset[str] = frozenset(
    {
        "cgpa",
        "sgpa",
        "gpa",
        "id",
        "pdf",
        "url",
        "http",
        "https",
        "aadhaar",
        "aadhar",
        "pan",
        "b.e",
        "b.e.",
        "b.tech",
        "m.tech",
        "ug",
        "pg",
        "cse",
        "ise",
        "ece",
        "eee",
        "aiml",
        "aids",
        "ete",
        "tce",
        "eie",
        "iem",
        "me",
        "cv",
        "bt",
        "ch",
        "sem",
        "semester",
        "batch",
        "nlp",
        "sql",
        "ai",
        "ml",
        "lpa",
        "inr",
        "rs",
        "am",
        "pm",
        "cie",
        "see",
        "viva",
        "faq",
        "sop",
    }
)

_COMPILED_LOCATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE) for pattern in ACADEMIC_LOCATION_PATTERNS
]

_SUPPLEMENTARY_MONEY_PATTERN = re.compile(
    r"(?:(?:Rs\.?|INR|₹)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?|k))?|\b\d+(?:\.\d+)?\s*LPA\b)",
    re.IGNORECASE,
)

_SUPPLEMENTARY_TIME_PATTERN = re.compile(
    r"\b(?:(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|a\.m\.|p\.m\.))?|(?:1[0-2]|[1-9])\s*(?:AM|PM|a\.m\.|p\.m\.))\b"
)

_SUPPLEMENTARY_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)(?:\s*,?\s*\d{4})?"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?)\b",
    re.IGNORECASE,
)


def _clean_entity_text(text: str) -> str:
    """Normalize whitespace and trim edge punctuation on extracted entity spans."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned.strip(".,;:|()[]{}")


def _remove_contained_substrings(items: list[str]) -> list[str]:
    """Remove shorter duplicate phrases already contained within longer matched items."""
    deduped = deduplicate_preserve_order(items, case_insensitive=True)
    result: list[str] = []
    lowered_all = [item.lower() for item in deduped]
    for idx, item in enumerate(deduped):
        item_low = lowered_all[idx]
        is_subset = any(
            j != idx and item_low != other_low and re.search(rf"\b{re.escape(item_low)}\b", other_low)
            for j, other_low in enumerate(lowered_all)
        )
        if not is_subset:
            result.append(item)
    return result


def extract_entities(
    notice_text: str, nlp: Language | None = None
) -> dict[str, list[str]]:
    """Extract academic notice entities using spaCy NER and domain location rules."""
    validate_notice_text(notice_text)
    spacy_nlp = nlp if nlp is not None else load_spacy_model()
    doc = spacy_nlp(notice_text)

    organizations: list[str] = []
    persons: list[str] = []
    dates: list[str] = []
    times: list[str] = []
    locations: list[str] = []
    monetary_amounts: list[str] = []

    # Rule-based academic locations first so we can avoid misclassifying them as ORG
    rule_locations: list[str] = []
    for pattern in _COMPILED_LOCATION_PATTERNS:
        for match in pattern.finditer(notice_text):
            loc_text = _clean_entity_text(match.group(0))
            if loc_text and len(loc_text) > 1:
                rule_locations.append(loc_text)

    rule_location_lower = {loc.lower() for loc in rule_locations}

    for ent in doc.ents:
        ent_text = _clean_entity_text(ent.text)
        if not ent_text:
            continue
        ent_lower = ent_text.lower()

        if ent.label_ == "ORG":
            if ent_lower in _FALSE_ORG_TOKENS:
                continue
            if any(
                ent_lower == loc_low or ent_lower in loc_low or loc_low in ent_lower
                for loc_low in rule_location_lower
            ):
                continue
            organizations.append(ent_text)
        elif ent.label_ == "PERSON":
            if ent_lower in _FALSE_ORG_TOKENS:
                continue
            if any(
                ent_lower == loc_low or ent_lower in loc_low or loc_low in ent_lower
                for loc_low in rule_location_lower
            ):
                continue
            persons.append(ent_text)
        elif ent.label_ == "DATE":
            # Avoid noisy pure 4-digit graduation batch numbers like "2027"
            if re.fullmatch(r"\d{4}", ent_text):
                continue
            dates.append(ent_text)
        elif ent.label_ == "TIME":
            times.append(ent_text)
        elif ent.label_ in {"GPE", "LOC", "FAC"}:
            locations.append(ent_text)
        elif ent.label_ == "MONEY":
            monetary_amounts.append(ent_text)

    # Supplement spaCy with regex extraction for Indian currency, times, and dates
    for match in _SUPPLEMENTARY_MONEY_PATTERN.finditer(notice_text):
        val = _clean_entity_text(match.group(0))
        if val:
            monetary_amounts.append(val)

    for match in _SUPPLEMENTARY_TIME_PATTERN.finditer(notice_text):
        val = _clean_entity_text(match.group(0))
        if val and not any(val.lower() in existing.lower() for existing in times):
            times.append(val)

    for match in _SUPPLEMENTARY_DATE_PATTERN.finditer(notice_text):
        val = _clean_entity_text(match.group(0))
        if val and not any(val.lower() in existing.lower() for existing in dates):
            dates.append(val)

    locations.extend(rule_locations)

    return {
        "organizations": deduplicate_preserve_order(organizations, case_insensitive=True),
        "persons": deduplicate_preserve_order(persons, case_insensitive=True),
        "dates": _remove_contained_substrings(dates),
        "times": deduplicate_preserve_order(times, case_insensitive=True),
        "locations": _remove_contained_substrings(locations),
        "monetary_amounts": deduplicate_preserve_order(
            monetary_amounts, case_insensitive=True
        ),
    }
