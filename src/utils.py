"""Shared helper utilities for NoticeLens."""

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Iterable, TypeVar

import spacy
from spacy.language import Language

from src.config import FILE_ENCODING, MAX_INPUT_LENGTH, SPACY_MODEL_NAME

T = TypeVar("T")


def ensure_directory(path: Path) -> Path:
    """Create directory (and parents) if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding=FILE_ENCODING) as file_obj:
        return json.load(file_obj)


def write_json(data: Any, path: Path, indent: int = 2) -> Path:
    """Write data to a UTF-8 JSON file, creating parent directories if needed."""
    ensure_directory(path.parent)
    with path.open("w", encoding=FILE_ENCODING) as file_obj:
        json.dump(data, file_obj, indent=indent, ensure_ascii=False)
    return path


def deduplicate_preserve_order(
    items: Iterable[T], case_insensitive: bool = False
) -> list[T]:
    """Return unique items while preserving their original order of appearance."""
    seen: set[Any] = set()
    result: list[T] = []
    for item in items:
        key: Any = item.lower() if (case_insensitive and isinstance(item, str)) else item
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def validate_notice_text(
    notice_text: Any, max_length: int = MAX_INPUT_LENGTH
) -> str:
    """Validate raw academic notice input and raise descriptive errors on invalid input."""
    if not isinstance(notice_text, str):
        raise TypeError(
            f"Invalid notice input type: expected str, got {type(notice_text).__name__}."
        )
    if not notice_text.strip():
        raise ValueError("Notice text cannot be empty or contain only whitespace.")
    if len(notice_text) > max_length:
        raise ValueError(
            f"Notice text exceeds maximum allowed length of {max_length} characters "
            f"(received {len(notice_text)} characters)."
        )
    return notice_text


def check_language_support(text: str) -> list[str]:
    """Return warnings when input text contains non-English scripts or too few English words."""
    warnings: list[str] = []
    non_ascii_letters = [ch for ch in text if ch.isalpha() and not ch.isascii()]
    ascii_letters = [ch for ch in text if ch.isascii() and ch.isalpha()]

    if non_ascii_letters:
        total_letters = len(non_ascii_letters) + len(ascii_letters)
        ratio = len(non_ascii_letters) / max(total_letters, 1)
        if len(non_ascii_letters) >= 3 or ratio > 0.05:
            warnings.append(
                "Notice appears to contain unsupported or mixed-language characters; "
                "English NLP extraction may be incomplete."
            )

    english_words = re.findall(r"[A-Za-z]{2,}", text)
    if len(english_words) < 2:
        warnings.append(
            "Notice contains very few recognizable English words; "
            "classification and extraction reliability may be low."
        )

    return warnings


@lru_cache(maxsize=1)
def load_spacy_model(model_name: str = SPACY_MODEL_NAME) -> Language:
    """Load and cache the spaCy NLP model, raising an actionable error if missing."""
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' is not installed. "
            f"Install it with: python -m spacy download {model_name}"
        ) from exc


def split_sentences(text: str, nlp: Language | None = None) -> list[str]:
    """Split text into clean sentences while respecting line breaks and decimals/URLs."""
    if not isinstance(text, str) or not text.strip():
        return []

    spacy_nlp = nlp if nlp is not None else load_spacy_model()
    sentences: list[str] = []
    for raw_line in re.split(r"[\r\n]+", text):
        cleaned_line = raw_line.strip()
        if not cleaned_line:
            continue
        # Strip leading bullet markers such as '-', '*', or '•'
        cleaned_line = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", cleaned_line).strip()
        if not cleaned_line:
            continue
        doc = spacy_nlp(cleaned_line)
        for sent in doc.sents:
            sent_text = sent.text.strip()
            if sent_text:
                sentences.append(sent_text)
    return sentences
