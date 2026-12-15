"""Extraction of academic eligibility criteria from notices."""

import re
from typing import Any

from src.config import BRANCH_ALIASES, DEGREE_PATTERNS
from src.utils import deduplicate_preserve_order, split_sentences, validate_notice_text

_WORD_TO_NUM: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}

_ROMAN_TO_SEM: dict[str, int] = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
}

_CGPA_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:minimum\s+|min\.?\s+|required\s+)?cgpa\s*(?:of|>=|>|:|is|=)?\s*(-?\d+(?:\.\d+)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:minimum\s+|min\.?\s+|at\s+least\s+)?(-?\d+(?:\.\d+)?)\+?\s*cgpa(?:\s+(?:and|or)\s+above)?\b",
        re.IGNORECASE,
    ),
]

_PERCENTAGE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:minimum\s+(?:percentage|marks|aggregate)\s*(?:of|>=|:|is)?\s*|min\.?\s*|at\s+least\s*|>=?\s*)(-?\d+(?:\.\d+)?)\s*(?:%|percent(?:age)?\b)(?!\s+attendance)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(-?\d+(?:\.\d+)?)\s*(?:%|percent(?:age)?\b)(?!\s+attendance)\s*(?:and\s+above|or\s+above|aggregate|minimum|marks)\b",
        re.IGNORECASE,
    ),
]

_BATCH_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b((?:20\d{2})(?:\s*(?:,|/|and|&)\s*20\d{2})*)\s*(?:passing\s+out\s+batch(?:es)?|pass[-\s]?out\s+batch(?:es)?|batch(?:es)?|graduates?|graduating\s+batch(?:es)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:batch(?:es)?\s+of|graduates?\s+of|class\s+of|graduating\s+in|passing\s+out\s+in|pass[-\s]?out\s+in)\s*((?:20\d{2})(?:\s*(?:,|/|and|&)\s*20\d{2})*)\b",
        re.IGNORECASE,
    ),
]

_SEMESTER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(\d+(?:\s*(?:st|nd|rd|th))?(?:\s*(?:,|/|and|&)\s*\d+(?:st|nd|rd|th)?)*)\s*sem(?:ester)?s?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsem(?:ester)?s?\s*(?:[-:]\s*)?(\d+(?:\s*(?:,|/|and|&)\s*\d+)*)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(VIII|VII|VI|IV|III|II|V|I)\s+sem(?:ester)?s?\b"
    ),
]

_ELIGIBILITY_BRANCH_CUES = re.compile(
    r"\b(?:eligib\w*|branches?|open\s+(?:to|for)|students?\s+(?:of|from|in)|candidates?\s+(?:of|from)|"
    r"graduates?\s+(?:of|from)|only\s+for|applicable\s+(?:to|for)|restricted\s+to|"
    r"may\s+apply|can\s+apply|invited\s+to\s+apply|cgpa|backlogs?|arrears?|passing\s+out|batch)\b",
    re.IGNORECASE,
)

# Phrases where branch abbreviations refer to venues or organizers rather than eligible students
_NON_ELIGIBILITY_BRANCH_CONTEXTS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:CSE|ISE|ECE|EEE|ME|CV|Civil|AIML|AIDS|EIE|ETE|BT|IEM)\s+(?:Department\s+)?(?:Seminar\s+Hall|Lab|Laboratory|Block|Building|Wing|Auditorium)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:organized|hosted|conducted)\s+by\s+(?:the\s+)?Department\s+of\s+[A-Za-z\s,&]+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:HOD|Head\s+of\s+(?:the\s+)?Department)\s*,?\s*(?:Department\s+of\s+)?[A-Za-z\s,&]+",
        re.IGNORECASE,
    ),
]


def _extract_cgpa(text: str, warnings: list[str]) -> float | None:
    """Extract and validate minimum CGPA in range [0, 10]."""
    for pattern in _CGPA_PATTERNS:
        for match in pattern.finditer(text):
            raw_val = match.group(1)
            try:
                value = float(raw_val)
            except ValueError:
                continue
            if 0.0 <= value <= 10.0:
                return value
            warnings.append(
                f"Ignored out-of-range CGPA value '{raw_val}' (valid range is 0 to 10)."
            )
    return None


def _extract_percentage(text: str, warnings: list[str]) -> float | None:
    """Extract and validate minimum percentage in range [0, 100]."""
    for pattern in _PERCENTAGE_PATTERNS:
        for match in pattern.finditer(text):
            raw_val = match.group(1)
            try:
                value = float(raw_val)
            except ValueError:
                continue
            if 0.0 <= value <= 100.0:
                return value
            warnings.append(
                f"Ignored out-of-range percentage value '{raw_val}%' (valid range is 0 to 100)."
            )
    return None


def _extract_batches(text: str) -> list[int]:
    """Extract graduation batch years only when backed by batch/graduation cues."""
    batches: list[int] = []
    for pattern in _BATCH_PATTERNS:
        for match in pattern.finditer(text):
            years = re.findall(r"\b(20\d{2})\b", match.group(1))
            for yr in years:
                yr_int = int(yr)
                if 2015 <= yr_int <= 2040:
                    batches.append(yr_int)
    return deduplicate_preserve_order(batches)


def _extract_semesters(text: str) -> list[int]:
    """Extract eligible semester numbers (1-8)."""
    semesters: list[int] = []
    for pattern in _SEMESTER_PATTERNS:
        for match in pattern.finditer(text):
            segment = match.group(1)
            for num_str in re.findall(r"\d+", segment):
                sem_num = int(num_str)
                if 1 <= sem_num <= 8:
                    semesters.append(sem_num)
            for roman in re.findall(r"\b(VIII|VII|VI|IV|III|II|V|I)\b", segment):
                semesters.append(_ROMAN_TO_SEM[roman])
    return deduplicate_preserve_order(semesters)


def _extract_degrees(text: str) -> list[str]:
    """Extract degree requirements such as B.E., B.Tech, M.Tech, MCA."""
    found: list[tuple[int, str]] = []
    for degree_name, pattern_str in DEGREE_PATTERNS.items():
        flags = 0 if degree_name == "B.E." else re.IGNORECASE
        match = re.search(pattern_str, text, flags=flags)
        if match:
            found.append((match.start(), degree_name))
    found.sort(key=lambda item: item[0])
    return deduplicate_preserve_order([name for _, name in found])


def _extract_backlogs(text: str) -> bool | None:
    """Extract whether active backlogs are permitted (True/False) or unspecified (None)."""
    if re.search(
        r"\b(?:no|zero|0|without(?:\s+any)?)\s+(?:active\s+|standing\s+|current\s+|live\s+)?(?:backlogs?|arrears?)\b",
        text,
        re.IGNORECASE,
    ):
        return False

    if re.search(
        r"\b(?:active\s+|standing\s+)?(?:backlogs?|arrears?)\s+(?:are\s+)?not\s+(?:allowed|permitted)\b",
        text,
        re.IGNORECASE,
    ):
        return False

    max_match = re.search(
        r"\b(?:max(?:imum)?|up\s*to|at\s+most|not\s+more\s+than)\s+(?P<count>\d+|zero|one|two|three|four|five|six|seven|eight)\s+(?:active\s+|standing\s+)?(?:backlogs?|arrears?)\b",
        text,
        re.IGNORECASE,
    )
    if max_match:
        raw_count = max_match.group("count").lower()
        count = int(raw_count) if raw_count.isdigit() else _WORD_TO_NUM.get(raw_count, 0)
        return count > 0

    if re.search(
        r"\b(?:active\s+)?(?:backlogs?|arrears?)\s+(?:are\s+)?(?:allowed|permitted|accepted)\b",
        text,
        re.IGNORECASE,
    ):
        return True

    return None


def _extract_eligible_branches(text: str) -> list[str]:
    """Extract eligible branches only when supported by eligibility context."""
    sentences = split_sentences(text)
    matched_branches: list[tuple[int, str]] = []
    running_offset = 0

    for sentence in sentences:
        cleaned_sentence = sentence
        for non_elig_pattern in _NON_ELIGIBILITY_BRANCH_CONTEXTS:
            cleaned_sentence = non_elig_pattern.sub(" ", cleaned_sentence)

        if not _ELIGIBILITY_BRANCH_CUES.search(cleaned_sentence):
            running_offset += len(sentence) + 1
            continue

        # Ignore branches mentioned strictly inside "organized by ..." clauses
        for branch_code, aliases in BRANCH_ALIASES.items():
            for alias_pat in aliases:
                flags = 0 if branch_code in {"ME", "CV", "CH", "BT"} and alias_pat == rf"\b{branch_code}\b" else re.IGNORECASE
                for match in re.finditer(alias_pat, cleaned_sentence, flags=flags):
                    # Ensure single uppercase codes like ME/CV aren't ordinary words
                    if branch_code == "ME" and match.group(0) == "me":
                        continue
                    matched_branches.append((running_offset + match.start(), branch_code))
                    break

        running_offset += len(sentence) + 1

    matched_branches.sort(key=lambda item: item[0])
    return deduplicate_preserve_order([code for _, code in matched_branches])


def extract_eligibility_with_warnings(
    notice_text: str,
) -> tuple[dict[str, Any], list[str]]:
    """Extract eligibility criteria and any validation warnings."""
    validate_notice_text(notice_text)
    warnings: list[str] = []

    eligibility = {
        "minimum_cgpa": _extract_cgpa(notice_text, warnings),
        "minimum_percentage": _extract_percentage(notice_text, warnings),
        "graduation_batches": _extract_batches(notice_text),
        "eligible_branches": _extract_eligible_branches(notice_text),
        "eligible_semesters": _extract_semesters(notice_text),
        "degree_requirements": _extract_degrees(notice_text),
        "active_backlogs_allowed": _extract_backlogs(notice_text),
    }
    return eligibility, deduplicate_preserve_order(warnings)


def extract_eligibility(notice_text: str) -> dict[str, Any]:
    """Extract structured eligibility criteria from an academic notice."""
    eligibility, _ = extract_eligibility_with_warnings(notice_text)
    return eligibility
