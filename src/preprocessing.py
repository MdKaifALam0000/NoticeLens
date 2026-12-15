"""Text preprocessing utilities for NoticeLens classification."""

from functools import lru_cache
import re
import unicodedata

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

from src.config import NEGATION_WORDS

# Tokenizer that captures alphanumeric words and decimal numbers without punkt_tab
_WORD_TOKENIZER = RegexpTokenizer(r"[A-Za-z0-9]+(?:\.[0-9]+)?")

# Common English contractions expanded before punctuation removal to preserve negations
_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"([a-zA-Z]+)n['’]t\b", re.IGNORECASE), r"\1 not"),
    (re.compile(r"([a-zA-Z]+)['’]re\b", re.IGNORECASE), r"\1 are"),
    (re.compile(r"([a-zA-Z]+)['’]ve\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"([a-zA-Z]+)['’]ll\b", re.IGNORECASE), r"\1 will"),
]

# URLs and emails add noisy random tokens to TF-IDF vocabulary during classification
_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    """Load NLTK English stopwords while preserving meaningful negation terms."""
    try:
        base_stopwords = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        try:
            base_stopwords = set(stopwords.words("english"))
        except LookupError as exc:
            raise RuntimeError(
                "NLTK 'stopwords' corpus is not installed. "
                "Run: python -m nltk.downloader stopwords wordnet omw-1.4"
            ) from exc
    return frozenset(base_stopwords - set(NEGATION_WORDS))


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    """Instantiate and verify the NLTK WordNet lemmatizer."""
    lemmatizer = WordNetLemmatizer()
    try:
        lemmatizer.lemmatize("notices")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        try:
            lemmatizer.lemmatize("notices")
        except LookupError as exc:
            raise RuntimeError(
                "NLTK WordNet corpora are not installed. "
                "Run: python -m nltk.downloader stopwords wordnet omw-1.4"
            ) from exc
    return lemmatizer


def _validate_text_arg(text: object) -> str:
    """Validate that input is a string."""
    if not isinstance(text, str):
        raise TypeError(
            f"Expected text to be a string, got {type(text).__name__}."
        )
    return text


def normalize_text(text: str) -> str:
    """Normalize text for classification: lowercase, strip URLs/punctuation, collapse spaces."""
    _validate_text_arg(text)
    if not text.strip():
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = (
        normalized.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )

    for pattern, replacement in _CONTRACTIONS:
        normalized = pattern.sub(replacement, normalized)

    normalized = normalized.lower()
    normalized = _URL_PATTERN.sub(" ", normalized)
    normalized = _EMAIL_PATTERN.sub(" ", normalized)

    # Keep decimal points between digits (e.g., 7.5) while removing other punctuation
    normalized = re.sub(r"(?<!\d)\.(?!\d)", " ", normalized)
    normalized = re.sub(r"[^a-z0-9.\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def tokenize_text(text: str) -> list[str]:
    """Tokenize text deterministically into word and numeric tokens."""
    _validate_text_arg(text)
    if not text.strip():
        return []
    return _WORD_TOKENIZER.tokenize(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove English stopwords while preserving negation words (not, no, never, without)."""
    if not isinstance(tokens, list):
        raise TypeError(
            f"Expected tokens to be a list of strings, got {type(tokens).__name__}."
        )
    stop_words = _get_stopwords()
    cleaned: list[str] = []
    for token in tokens:
        if not isinstance(token, str):
            raise TypeError(
                f"Expected each token to be a str, got {type(token).__name__}."
            )
        tok = token.strip()
        if not tok:
            continue
        if tok.lower() not in stop_words:
            cleaned.append(tok)
    return cleaned


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Lemmatize tokens using WordNet for nouns and regular verb inflections."""
    if not isinstance(tokens, list):
        raise TypeError(
            f"Expected tokens to be a list of strings, got {type(tokens).__name__}."
        )
    lemmatizer = _get_lemmatizer()
    lemmatized: list[str] = []
    # Nouns ending in -ing/-ed that should not be reduced by verb lemmatization
    protected_tokens = {
        "training",
        "engineering",
        "evening",
        "morning",
        "building",
        "meeting",
        "briefing",
        "counseling",
        "counselling",
        "internship",
        "scholarship",
        "funding",
        "coding",
        "programming",
        "computing",
        "networking",
        "learning",
        "nothing",
        "something",
        "everything",
    }

    for token in tokens:
        if not isinstance(token, str):
            raise TypeError(
                f"Expected each token to be a str, got {type(token).__name__}."
            )
        lowered = token.lower().strip()
        if not lowered:
            continue
        if lowered.replace(".", "", 1).isdigit():
            lemmatized.append(lowered)
            continue

        noun_lemma = lemmatizer.lemmatize(lowered, pos="n")
        if noun_lemma != lowered:
            lemmatized.append(noun_lemma)
            continue

        if lowered not in protected_tokens and lowered.endswith(("ed", "ing")):
            verb_lemma = lemmatizer.lemmatize(lowered, pos="v")
            if verb_lemma != lowered and len(verb_lemma) >= 2:
                lemmatized.append(verb_lemma)
                continue

        lemmatized.append(noun_lemma)
    return lemmatized


def preprocess_text(text: str) -> str:
    """Run full deterministic preprocessing pipeline and return space-joined tokens."""
    _validate_text_arg(text)
    normalized = normalize_text(text)
    if not normalized:
        return ""
    tokens = tokenize_text(normalized)
    filtered = remove_stopwords(tokens)
    lemmatized = lemmatize_tokens(filtered)
    return " ".join(lemmatized)
