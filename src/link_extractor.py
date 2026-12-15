"""Extraction of registration links, URLs, and email addresses from notices."""

import re

from src.utils import deduplicate_preserve_order, validate_notice_text

# Match explicit http/https URLs, www.* URLs, and short Google Forms links without scheme
_LINK_PATTERN = re.compile(
    r"(?:https?://[^\s<>\"'`]+|www\.[^\s<>\"'`]+|forms\.gle/[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


def _clean_trailing_punctuation(url: str) -> str:
    """Remove trailing sentence punctuation while preserving balanced parentheses in URLs."""
    cleaned = url.strip()
    while cleaned and cleaned[-1] in ".,;:!?'\"[]{}":
        cleaned = cleaned[:-1]
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1]
        while cleaned and cleaned[-1] in ".,;:!?'\"":
            cleaned = cleaned[:-1]
    return cleaned


def extract_links(notice_text: str) -> dict[str, list[str]]:
    """Extract deduplicated URLs/registration links and email addresses offline."""
    validate_notice_text(notice_text)

    raw_links = _LINK_PATTERN.findall(notice_text)
    cleaned_links = [
        cleaned
        for raw_link in raw_links
        if (cleaned := _clean_trailing_punctuation(raw_link))
    ]

    # Mask extracted link spans before matching emails to avoid false positives inside URLs
    masked_text = _LINK_PATTERN.sub(" ", notice_text)
    raw_emails = _EMAIL_PATTERN.findall(masked_text)

    return {
        "links": deduplicate_preserve_order(cleaned_links),
        "email_addresses": deduplicate_preserve_order(raw_emails, case_insensitive=True),
    }
