"""Unit tests for src.preprocessing."""

import pytest

from src.preprocessing import (
    lemmatize_tokens,
    normalize_text,
    preprocess_text,
    remove_stopwords,
    tokenize_text,
)


def test_normalize_text_lowercasing_and_whitespace() -> None:
    raw = "  Submit   the   NLP   Assignment\tBEFORE   5 PM!!  "
    assert normalize_text(raw) == "submit the nlp assignment before 5 pm"


def test_normalize_text_preserves_decimals_and_expands_contractions() -> None:
    raw = "Students with 7.5 CGPA don't need to wait; won't apply later."
    normalized = normalize_text(raw)
    assert "7.5" in normalized
    assert "do not" in normalized
    assert "will not" in normalized


def test_normalize_text_strips_urls_and_emails() -> None:
    raw = "Register at https://forms.example.com/drive or email tpo@sit.ac.in."
    normalized = normalize_text(raw)
    assert "https" not in normalized
    assert "tpo@sit.ac.in" not in normalized
    assert "register" in normalized


def test_tokenize_text_handles_words_and_decimals() -> None:
    tokens = tokenize_text("minimum cgpa 7.5 before 18 december")
    assert tokens == ["minimum", "cgpa", "7.5", "before", "18", "december"]


def test_remove_stopwords_preserves_meaningful_negations() -> None:
    tokens = ["students", "must", "not", "have", "no", "never", "without", "the", "a"]
    filtered = remove_stopwords(tokens)
    for neg in ("not", "no", "never", "without"):
        assert neg in filtered
    assert "the" not in filtered
    assert "a" not in filtered


def test_lemmatize_tokens_reduces_inflections_and_protects_domain_nouns() -> None:
    tokens = ["students", "notices", "submitted", "applying", "training", "engineering"]
    lemmas = lemmatize_tokens(tokens)
    assert lemmas == ["student", "notice", "submit", "apply", "training", "engineering"]


def test_preprocess_text_is_deterministic_and_handles_empty() -> None:
    sample = "Students must submit the assignments before Friday."
    first = preprocess_text(sample)
    second = preprocess_text(sample)
    assert first == second
    assert "student" in first
    assert "assignment" in first
    assert preprocess_text("") == ""
    assert preprocess_text("   \n\t  ") == ""


def test_preprocessing_rejects_invalid_input_types() -> None:
    with pytest.raises(TypeError):
        normalize_text(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tokenize_text(12345)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        preprocess_text(["not", "a", "string"])  # type: ignore[arg-type]
