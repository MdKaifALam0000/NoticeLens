"""Deadline and event date extraction with timezone-aware date resolution."""

from datetime import date, datetime, timedelta
import re
from typing import Any
from zoneinfo import ZoneInfo

import dateparser
from spacy.language import Language

from src.config import DEFAULT_TIMEZONE
from src.utils import split_sentences, validate_notice_text

_MONTH_NAMES = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
_WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
_WEEKDAY_INDEX: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

# Match explicit numeric, named-month, relative, and vague temporal expressions
_OPTIONAL_WEEKDAY = rf"(?:(?:{_WEEKDAYS}),?\s+)?"
_DATE_EXPR_PATTERN = re.compile(
    rf"(?P<iso>{_OPTIONAL_WEEKDAY}\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b)"
    rf"|(?P<dmy>{_OPTIONAL_WEEKDAY}\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}\b)"
    rf"|(?P<day_month>{_OPTIONAL_WEEKDAY}\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_NAMES})\b(?:\s*,?\s*\d{{4}})?)"
    rf"|(?P<month_day>{_OPTIONAL_WEEKDAY}\b(?:{_MONTH_NAMES})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?\b)"
    rf"|(?P<relative>\b(?:day\s+after\s+tomorrow|tomorrow|today|(?:this|next)\s+(?:{_WEEKDAYS})|(?:{_WEEKDAYS}))\b)"
    rf"|(?P<vague>\b(?:next\s+week|this\s+week|end\s+of\s+(?:the\s+|this\s+)?(?:week|month|semester)|to\s+be\s+announced|tba|shortly)\b)",
    re.IGNORECASE,
)

_TIME_PATTERN = re.compile(
    r"\b(?:(?P<h24>[01]?\d|2[0-3]):(?P<m24>[0-5]\d)(?:\s*(?P<ampm1>AM|PM|a\.m\.|p\.m\.))?"
    r"|(?P<h12>1[0-2]|[1-9])\s*(?P<ampm2>AM|PM|a\.m\.|p\.m\.))\b",
    re.IGNORECASE,
)

_DEADLINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bno\s+later\s+than\b", re.IGNORECASE),
    re.compile(r"\bon\s+or\s+before\b", re.IGNORECASE),
    re.compile(r"\blast\s+date\b", re.IGNORECASE),
    re.compile(r"\bdue\s+(?:date|by|on)\b", re.IGNORECASE),
    re.compile(r"\bdeadline\b", re.IGNORECASE),
    re.compile(r"\bapplications?\s+close\b", re.IGNORECASE),
    re.compile(r"\bregistrations?\s+close[sd]?\b", re.IGNORECASE),
    re.compile(r"\bportal\s+closes?\b", re.IGNORECASE),
    re.compile(r"\bsubmit(?:ted)?\s+(?:before|by|on\s+or\s+before)\b", re.IGNORECASE),
    re.compile(r"\bregister\s+(?:before|by|on\s+or\s+before)\b", re.IGNORECASE),
    re.compile(r"\bapply\s+(?:before|by|on\s+or\s+before)\b", re.IGNORECASE),
    re.compile(r"\bupload(?:ed)?\s+(?:before|by|on\s+or\s+before)\b", re.IGNORECASE),
    re.compile(r"\bpay\s+(?:before|by|on\s+or\s+before)\b", re.IGNORECASE),
    re.compile(r"\bcomplete\s+(?:before|by|on\s+or\s+before)\b", re.IGNORECASE),
    re.compile(r"\blatest\s+by\b", re.IGNORECASE),
    re.compile(r"\b(?:before|by|until|till)\b", re.IGNORECASE),
]

_EVENT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bconducted\s+on\b", re.IGNORECASE),
    re.compile(r"\bscheduled\s+(?:on|for)\b", re.IGNORECASE),
    re.compile(r"\bheld\s+on\b", re.IGNORECASE),
    re.compile(r"\btakes?\s+place\s+on\b", re.IGNORECASE),
    re.compile(r"\bexamination\s+(?:on|starts?\s+on|begins?\s+on|commences?\s+on)\b", re.IGNORECASE),
    re.compile(r"\bstarts?\s+on\b", re.IGNORECASE),
    re.compile(r"\bcommences?\s+on\b", re.IGNORECASE),
    re.compile(r"\bbegins?\s+on\b", re.IGNORECASE),
    re.compile(r"\borganized\s+on\b", re.IGNORECASE),
    re.compile(r"\bevent\s+(?:on|starts?\s+on)\b", re.IGNORECASE),
    re.compile(r"\bclosed\s+on\b", re.IGNORECASE),
    re.compile(r"\bholiday\s+on\b", re.IGNORECASE),
    re.compile(r"\bpostponed\s+to\b", re.IGNORECASE),
    re.compile(r"\brescheduled\s+(?:to|for|on)\b", re.IGNORECASE),
]


def _resolve_reference_datetime(
    reference_date: datetime | date | str | None, timezone_name: str = DEFAULT_TIMEZONE
) -> datetime:
    """Normalize optional reference_date into a timezone-aware datetime in Asia/Kolkata."""
    tz = ZoneInfo(timezone_name)
    if reference_date is None:
        return datetime.now(tz)
    if isinstance(reference_date, datetime):
        if reference_date.tzinfo is None:
            return reference_date.replace(tzinfo=tz)
        return reference_date.astimezone(tz)
    if isinstance(reference_date, date):
        return datetime(
            reference_date.year, reference_date.month, reference_date.day, tzinfo=tz
        )
    if isinstance(reference_date, str):
        stripped = reference_date.strip()
        try:
            iso_dt = datetime.fromisoformat(stripped)
            if iso_dt.tzinfo is None:
                return iso_dt.replace(tzinfo=tz)
            return iso_dt.astimezone(tz)
        except ValueError:
            pass
        parsed = dateparser.parse(
            stripped,
            settings={
                "DATE_ORDER": "DMY",
                "TIMEZONE": timezone_name,
                "RETURN_AS_TIMEZONE_AWARE": True,
            },
        )
        if parsed is None:
            raise ValueError(f"Could not parse reference_date: {reference_date!r}")
        return parsed.astimezone(tz)
    raise TypeError(
        f"reference_date must be datetime, date, str, or None; got {type(reference_date).__name__}."
    )


def _parse_time_expression(time_str: str) -> str | None:
    """Convert matched time string into 24-hour HH:MM format."""
    match = _TIME_PATTERN.search(time_str)
    if not match:
        return None

    if match.group("h24") is not None:
        hour = int(match.group("h24"))
        minute = int(match.group("m24"))
        ampm = match.group("ampm1")
        if ampm:
            ampm_clean = ampm.replace(".", "").lower()
            if hour == 12 and ampm_clean == "am":
                hour = 0
            elif 1 <= hour <= 11 and ampm_clean == "pm":
                hour += 12
        return f"{hour:02d}:{minute:02d}"

    hour = int(match.group("h12"))
    ampm = (match.group("ampm2") or "").replace(".", "").lower()
    if hour == 12 and ampm == "am":
        hour = 0
    elif 1 <= hour <= 11 and ampm == "pm":
        hour += 12
    return f"{hour:02d}:00"


def _resolve_date_expression(
    raw_expr: str,
    group_name: str,
    ref_dt: datetime,
    timezone_name: str = DEFAULT_TIMEZONE,
) -> tuple[str | None, str | None]:
    """Resolve matched date expression to YYYY-MM-DD or return (None, warning)."""
    cleaned = re.sub(r"\s+", " ", raw_expr).strip()
    if group_name in {"iso", "dmy", "day_month", "month_day"}:
        cleaned = re.sub(
            rf"^(?:{_WEEKDAYS}),?\s+", "", cleaned, flags=re.IGNORECASE
        ).strip()

    if group_name == "vague":
        return None, (
            f"Could not confidently resolve relative/vague date expression '{cleaned}'."
        )

    if group_name == "iso":
        try:
            dt = datetime.strptime(cleaned, "%Y-%m-%d")
            return dt.strftime("%Y-%m-%d"), None
        except ValueError:
            return None, f"Invalid ISO date expression '{cleaned}'."

    if group_name == "dmy":
        parts = re.split(r"[./-]", cleaned)
        if len(parts) == 3:
            day_i, month_i, year_i = int(parts[0]), int(parts[1]), int(parts[2])
            if year_i < 100:
                year_i += 2000
            try:
                dt = date(year_i, month_i, day_i)
                return dt.isoformat(), None
            except ValueError:
                return None, f"Invalid day-month-year date expression '{cleaned}'."

    if group_name == "relative":
        low = cleaned.lower()
        base_date = ref_dt.date()
        if low == "today":
            return base_date.isoformat(), None
        if low == "tomorrow":
            return (base_date + timedelta(days=1)).isoformat(), None
        if low.startswith("day after tomorrow"):
            return (base_date + timedelta(days=2)).isoformat(), None

        weekday_match = re.search(rf"(?:(?P<mod>this|next)\s+)?(?P<wd>{_WEEKDAYS})", low, re.IGNORECASE)
        if weekday_match:
            target_idx = _WEEKDAY_INDEX[weekday_match.group("wd").lower()]
            mod = (weekday_match.group("mod") or "").lower()
            delta = (target_idx - base_date.weekday()) % 7
            if delta == 0:
                delta = 7
            elif mod == "next" and delta <= 2:
                # In academic notices, 'next Monday' on Sunday may mean +1 or +8; keep upcoming if >2 else next week?
                # Keep deterministic upcoming weekday occurrence when delta > 0, or +7 if same day.
                pass
            return (base_date + timedelta(days=delta)).isoformat(), None

    # Named month with or without explicit year (e.g. "18 December 2026" or "18 December")
    normalized_expr = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    has_year = bool(re.search(r"\b\d{4}\b", normalized_expr))
    naive_ref = ref_dt.replace(tzinfo=None)

    parsed = dateparser.parse(
        normalized_expr,
        settings={
            "DATE_ORDER": "DMY",
            "TIMEZONE": timezone_name,
            "RELATIVE_BASE": naive_ref,
            "PREFER_DATES_FROM": "future" if not has_year else "current_period",
            "STRICT_PARSING": has_year,
        },
    )
    if parsed is not None:
        return parsed.date().isoformat(), None

    return None, f"Could not confidently resolve date expression '{cleaned}'."


def _has_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    """Return True if any keyword appears as a whole word or phrase in text."""
    return any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)


def _classify_context(
    left_context: str,
    full_sentence: str,
    is_first_date: bool,
) -> tuple[str, str]:
    """Classify a date mention into ('deadline' | 'event', fine_grained_type)."""
    ctx_lower = left_context.lower()
    sent_lower = full_sentence.lower()

    has_deadline_cue = any(pat.search(ctx_lower) for pat in _DEADLINE_PATTERNS)
    has_event_cue = any(pat.search(ctx_lower) for pat in _EVENT_PATTERNS)

    # Disambiguate when generic "before" or "by" appears vs explicit event verbs
    is_deadline = has_deadline_cue and not has_event_cue

    # Fallback check on sentence-level cues if local left context is terse (e.g., "Deadline: 18 Dec 2026")
    if not has_deadline_cue and not has_event_cue:
        if _has_keyword(
            sent_lower,
            ("deadline", "last date", "due date", "applications close", "registration closes"),
        ) and is_first_date:
            is_deadline = True

    combined = f"{ctx_lower} {sent_lower}"
    if is_deadline:
        if _has_keyword(ctx_lower, ("assignment", "lab record", "project report", "homework")) or (
            _has_keyword(sent_lower, ("assignment",))
            and not _has_keyword(ctx_lower, ("register", "apply"))
        ):
            return "deadline", "assignment_submission"
        if _has_keyword(ctx_lower, ("register", "registration", "enroll", "enrol", "sign up")):
            return "deadline", "registration"
        if _has_keyword(ctx_lower, ("apply", "application")):
            return "deadline", "application"
        if _has_keyword(ctx_lower, ("fee", "fees", "pay", "payment")):
            return "deadline", "payment"
        if _has_keyword(ctx_lower, ("submit", "submission", "upload")):
            if _has_keyword(sent_lower, ("scholarship", "application")):
                return "deadline", "application"
            return "deadline", "submission"
        if _has_keyword(sent_lower, ("scholarship", "application")):
            return "deadline", "application"
        if _has_keyword(sent_lower, ("register", "registration")):
            return "deadline", "registration"
        return "deadline", "deadline"

    # Event or other mentioned date
    if _has_keyword(
        combined,
        ("placement", "drive", "recruitment", "hiring", "pre-placement", "interview"),
    ):
        return "event", "placement"
    if _has_keyword(
        combined,
        ("examination", "exam", "cie", "see", "viva", "semester exam", "test"),
    ):
        return "event", "examination"
    if _has_keyword(
        combined,
        ("workshop", "seminar", "webinar", "hackathon", "bootcamp", "fdp", "training"),
    ):
        return "event", "workshop"
    return "event", "other"


def _find_attached_time(sentence: str, date_match: re.Match[str], next_date_start: int | None) -> str | None:
    """Find a time expression attached to the given date match within the same clause."""
    end_limit = next_date_start if next_date_start is not None else len(sentence)
    after_slice = sentence[date_match.end() : min(end_limit, date_match.end() + 28)]
    after_time = re.match(r"^\s*(?:at|by|around|from|@)?\s*(?P<t>.+)", after_slice, re.IGNORECASE)
    if after_time:
        # Stop before another clause delimiter
        clause_part = re.split(r"[.;]|(?:\band\b)", after_time.group("t"), maxsplit=1)[0]
        parsed = _parse_time_expression(clause_part)
        if parsed is not None:
            return parsed

    # Also check immediately preceding time, e.g., "before 5 PM on 18 December 2026"
    before_start = max(0, date_match.start() - 28)
    before_slice = sentence[before_start : date_match.start()]
    if re.search(r"\b(?:on|of)\s*$", before_slice, re.IGNORECASE):
        parsed = _parse_time_expression(before_slice)
        if parsed is not None:
            return parsed
    return None


def extract_deadlines_and_events(
    notice_text: str,
    reference_date: datetime | date | str | None = None,
    nlp: Language | None = None,
) -> dict[str, Any]:
    """Extract and classify deadlines and event dates with source sentences."""
    validate_notice_text(notice_text)
    ref_dt = _resolve_reference_datetime(reference_date, DEFAULT_TIMEZONE)
    sentences = split_sentences(notice_text, nlp=nlp)

    deadlines: list[dict[str, Any]] = []
    event_dates: list[dict[str, Any]] = []
    warnings: list[str] = []

    for sentence in sentences:
        sent_lower = sentence.lower()
        is_cancelled = bool(re.search(r"\b(?:cancel(?:led|ed)?|called\s+off)\b", sent_lower))

        matches = list(_DATE_EXPR_PATTERN.finditer(sentence))
        if not matches:
            continue

        prev_end = 0
        for idx, match in enumerate(matches):
            group_name = match.lastgroup or "other"
            raw_expr = match.group(0).strip()

            # Skip standalone weekdays if preceded by "every" (e.g. "every Monday")
            preceding_word = sentence[max(0, match.start() - 12) : match.start()].lower()
            if group_name == "relative" and "every" in preceding_word:
                prev_end = match.end()
                continue

            # Determine local context since previous date or clause break
            local_segment = sentence[prev_end : match.start()]
            # Split local segment on strong conjunction/punctuation to isolate immediate clause
            clause_pieces = re.split(r"[;,.]|\band\b", local_segment, flags=re.IGNORECASE)
            immediate_context = clause_pieces[-1] if clause_pieces else local_segment
            # Keep slightly wider context if immediate piece is empty
            if len(immediate_context.strip()) < 3 and len(clause_pieces) >= 2:
                immediate_context = " ".join(clause_pieces[-2:])

            next_start = matches[idx + 1].start() if idx + 1 < len(matches) else None
            attached_time = _find_attached_time(sentence, match, next_start)
            resolved_date, warn_msg = _resolve_date_expression(
                raw_expr, group_name, ref_dt, DEFAULT_TIMEZONE
            )

            # Skip vague phrases that don't actually sit inside a deadline/event cue
            if group_name == "vague" and not (
                any(pat.search(immediate_context.lower()) for pat in _DEADLINE_PATTERNS)
                or any(pat.search(immediate_context.lower()) for pat in _EVENT_PATTERNS)
            ):
                prev_end = match.end()
                continue

            if warn_msg:
                warnings.append(warn_msg)

            role, subtype = _classify_context(
                immediate_context, sentence, is_first_date=(idx == 0)
            )

            if is_cancelled:
                warnings.append(
                    f"Date mention '{raw_expr}' appears in a cancellation statement and was excluded: '{sentence}'."
                )
                prev_end = match.end()
                continue

            record: dict[str, Any] = {
                "type": subtype,
                "date": resolved_date,
                "time": attached_time,
                "source_sentence": sentence,
            }
            if resolved_date is None:
                record["original_expression"] = raw_expr

            if role == "deadline":
                deadlines.append(record)
            else:
                event_dates.append(record)

            prev_end = match.end()

    return {
        "deadlines": deadlines,
        "event_dates": event_dates,
        "warnings": warnings,
    }
