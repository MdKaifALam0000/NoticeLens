"""Actionable instruction and required document extraction using spaCy POS/DEP parsing."""

import re

from spacy.language import Language
from spacy.tokens import Span, Token

from src.config import DOCUMENT_PATTERNS
from src.utils import (
    deduplicate_preserve_order,
    load_spacy_model,
    split_sentences,
    validate_notice_text,
)

# Core student action verbs
_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "register",
        "apply",
        "submit",
        "upload",
        "attend",
        "complete",
        "fill",
        "bring",
        "carry",
        "report",
        "download",
        "verify",
        "pay",
        "confirm",
        "collect",
        "appear",
        "enroll",
        "enrol",
        "join",
        "produce",
        "update",
        "renew",
        "send",
        "forward",
        "follow",
        "adhere",
        "comply",
        "ensure",
        "avoid",
        "refrain",
        "return",
    }
)

# Verb lemmatization aliases for imperative/nominal quirks in en_core_web_sm
_VERB_LEMMA_MAP: dict[str, str] = {
    "sign": "register",
}

_REQUIRED_MARKERS = re.compile(
    r"\b(?:must|required\s+to|need\s+to|needs\s+to|mandatory|compulsory|have\s+to|has\s+to|"
    r"instructed\s+to|directed\s+to|essential\s+to|shall)\b",
    re.IGNORECASE,
)
_RECOMMENDED_MARKERS = re.compile(
    r"\b(?:should|advised\s+to|encouraged\s+to|recommended\s+to|expected\s+to)\b",
    re.IGNORECASE,
)
_REQUESTED_MARKERS = re.compile(
    r"\b(?:requested\s+to|asked\s+to|kindly|please)\b",
    re.IGNORECASE,
)

# Completed, cancelled, or exempted statements must not yield pending actions
_COMPLETED_OR_EXEMPT_PATTERN = re.compile(
    r"\b(?:was\s+conducted|were\s+conducted|has\s+been\s+conducted|have\s+been\s+conducted|"
    r"has\s+been\s+cancel(?:led|ed)|was\s+cancel(?:led|ed)|have\s+been\s+closed|has\s+closed|"
    r"registrations?\s+(?:are|have\s+been)\s+closed|already\s+(?:registered|submitted|completed|paid)|"
    r"need\s+not|do\s+not\s+need\s+to|don't\s+need\s+to|not\s+required\s+to|"
    r"was\s+completed|were\s+submitted|were\s+announced|was\s+postponed|has\s+been\s+postponed)\b",
    re.IGNORECASE,
)

_PROHIBITION_PATTERN = re.compile(
    r"\b(?:do\s+not|don't|must\s+not|mustn't|should\s+not|shouldn't|shall\s+not|"
    r"not\s+allowed\s+to|not\s+permitted\s+to|prohibited\s+from|strictly\s+prohibited|"
    r"barred\s+from|never|avoid\s+\w+ing)\b",
    re.IGNORECASE,
)

# Non-student subjects indicate descriptive/administrative announcements
_NON_STUDENT_SUBJECTS: frozenset[str] = frozenset(
    {
        "company",
        "organization",
        "organisation",
        "college",
        "institute",
        "university",
        "department",
        "cell",
        "committee",
        "board",
        "office",
        "portal",
        "library",
        "workshop",
        "seminar",
        "drive",
        "examination",
        "exam",
        "session",
        "scholarship",
        "notice",
        "it",
        "this",
        "that",
        "which",
    }
)

_ACTION_TYPE_BY_VERB: dict[str, str] = {
    "register": "registration",
    "enroll": "registration",
    "enrol": "registration",
    "apply": "application",
    "submit": "submission",
    "upload": "submission",
    "send": "submission",
    "forward": "submission",
    "bring": "document",
    "carry": "document",
    "produce": "document",
    "download": "document",
    "collect": "document",
    "attend": "attendance",
    "report": "attendance",
    "appear": "attendance",
    "join": "attendance",
    "pay": "payment",
    "verify": "verification",
    "confirm": "verification",
    "update": "verification",
    "renew": "verification",
    "complete": "completion",
    "fill": "completion",
}


def extract_required_documents(notice_text: str) -> list[str]:
    """Extract canonical required documents explicitly mentioned in the notice."""
    validate_notice_text(notice_text)
    found: list[tuple[int, str]] = []
    for doc_name, patterns in DOCUMENT_PATTERNS.items():
        for pattern_str in patterns:
            match = re.search(pattern_str, notice_text, re.IGNORECASE)
            if match:
                found.append((match.start(), doc_name))
                break
    found.sort(key=lambda item: item[0])
    return deduplicate_preserve_order([name for _, name in found])


def _get_subject_tokens(verb_token: Token) -> list[Token]:
    """Collect nsubj / nsubjpass tokens attached to the verb or its conjugated head."""
    subjects = [
        child for child in verb_token.children if child.dep_ in {"nsubj", "nsubjpass"}
    ]
    if not subjects and verb_token.dep_ == "conj" and verb_token.head is not None:
        subjects = [
            child
            for child in verb_token.head.children
            if child.dep_ in {"nsubj", "nsubjpass"}
        ]
    return subjects


def _is_student_or_imperative_subject(verb_token: Token) -> bool:
    """Return True if verb is an imperative or has a student/candidate subject."""
    subjects = _get_subject_tokens(verb_token)
    if not subjects:
        # Check if clause starts with imperative-like verb (not passive past participle)
        return verb_token.tag_ != "VBN"
    for subj in subjects:
        subj_low = subj.text.lower()
        if subj.ent_type_ == "ORG" or subj_low in _NON_STUDENT_SUBJECTS:
            return False
        if subj.dep_ == "nsubjpass":
            # Passive obligations like "Application must be submitted" or "Students are required to register"
            if subj_low in {"students", "candidates", "applicants", "participants", "all", "you"}:
                return True
            has_modal_or_obligation = any(
                child.dep_ in {"aux", "auxpass"} and child.text.lower() in {"must", "should", "shall", "required"}
                for child in verb_token.children
            )
            return has_modal_or_obligation
    return True


def _detect_requirement_level(clause_text: str, is_prohibited: bool, has_modal: bool) -> str:
    """Determine obligation strength for an extracted action clause."""
    if is_prohibited:
        return "prohibited"
    if _REQUIRED_MARKERS.search(clause_text):
        return "required"
    if _RECOMMENDED_MARKERS.search(clause_text):
        return "recommended"
    if _REQUESTED_MARKERS.search(clause_text):
        return "requested"
    if has_modal:
        return "required"
    return "instruction"


def _classify_action_type(verb_lemma: str, clause_text: str, is_prohibited: bool) -> str:
    """Map verb and clause context to a semantic action category."""
    if is_prohibited:
        return "prohibition"
    if verb_lemma in _ACTION_TYPE_BY_VERB:
        return _ACTION_TYPE_BY_VERB[verb_lemma]
    if any(
        re.search(pat, clause_text, re.IGNORECASE)
        for patterns in DOCUMENT_PATTERNS.values()
        for pat in patterns
    ):
        return "document"
    return "general"


def _format_action_phrase(raw_phrase: str) -> str:
    """Clean and capitalize a verb-led action phrase."""
    cleaned = re.sub(r"\s+", " ", raw_phrase).strip(" .,:;-")
    cleaned = re.sub(
        r"^(?:kindly|please|also|then|and|students\s+must|candidates\s+must|you\s+must)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def _extract_clauses_from_sentence(sent: Span) -> list[tuple[Token, str, bool]]:
    """Use POS/dependency structure to isolate verb-led actionable segments."""
    tokens = list(sent)
    candidate_verbs: list[Token] = []

    for tok in tokens:
        lemma = _VERB_LEMMA_MAP.get(tok.lemma_.lower(), tok.lemma_.lower())
        text_low = tok.text.lower()
        has_prohibition_neg = any(
            ch.dep_ == "neg" or ch.text.lower() in {"not", "never"}
            for ch in tok.children
        ) and any(
            ch.dep_ == "aux" and ch.text.lower() in {"do", "does", "must", "should", "shall"}
            for ch in tok.children
        )
        if tok.pos_ in {"VERB", "AUX"} and (
            lemma in _ACTION_VERBS or text_low in _ACTION_VERBS or has_prohibition_neg
        ):
            if tok.dep_ in {"ROOT", "conj", "xcomp", "ccomp", "advcl"} or (
                tok.i == sent.start and tok.tag_ in {"VB", "VBP"}
            ):
                candidate_verbs.append(tok)
        elif tok.i == sent.start and text_low in _ACTION_VERBS:
            # Handle spaCy occasionally tagging initial imperative verbs (e.g., "Fill", "Bring") as NOUN
            candidate_verbs.append(tok)

    # Filter verbs that only serve as modifiers inside nouns or non-student clauses
    filtered_verbs: list[Token] = []
    for verb in candidate_verbs:
        # Skip auxiliary/modal parent when xcomp child is the actual action (e.g., "need to submit")
        if verb.lemma_.lower() in {"need", "require", "request", "ask", "advise"} and any(
            child.dep_ == "xcomp" and child.lemma_.lower() in _ACTION_VERBS
            for child in verb.children
        ):
            continue
        if not _is_student_or_imperative_subject(verb):
            continue
        filtered_verbs.append(verb)

    if not filtered_verbs:
        return []

    clauses: list[tuple[Token, str, bool]] = []
    for idx, verb in enumerate(filtered_verbs):
        # Determine clause start (include negation like "Do not" / "must not" if directly attached)
        start_idx = verb.i
        neg_children = [
            ch for ch in verb.children if ch.dep_ == "neg" or ch.text.lower() in {"not", "never"}
        ]
        aux_children = [
            ch for ch in verb.children if ch.dep_ == "aux" and ch.text.lower() in {"do", "does", "must", "should", "will", "shall"}
        ]
        # Check for "Do not <verb>" or "Students must not <verb>"
        has_neg = bool(neg_children)
        if has_neg:
            earlier = [t.i for t in aux_children + neg_children if t.i < verb.i]
            if earlier:
                start_idx = min(earlier)
            # If imperative "Do not <verb>", keep "Do not"; strip "must" for positive phrasing unless negative
            if any(t.text.lower() in {"must", "should", "shall"} for t in aux_children):
                # e.g. "Students must not bring..." -> keep "Must not bring..."
                pass

        end_idx = filtered_verbs[idx + 1].i if idx + 1 < len(filtered_verbs) else sent.end
        # Trim trailing conjunction/aux leading into the next verb
        while end_idx > start_idx + 1:
            last_tok = sent.doc[end_idx - 1]
            if last_tok.text.lower() in {"and", "or", ",", ";", "to", "must", "should", "do", "not"}:
                end_idx -= 1
            else:
                break

        span_text = sent.doc[start_idx:end_idx].text
        # Detect obligation modal on this verb or its coordinated head
        has_modal = any(
            ch.dep_ == "aux" and ch.text.lower() in {"must", "should", "shall"}
            for ch in verb.children
        ) or (
            verb.dep_ == "conj"
            and verb.head is not None
            and any(
                ch.dep_ == "aux" and ch.text.lower() in {"must", "should", "shall"}
                for ch in verb.head.children
            )
        )
        clauses.append((verb, span_text, has_modal))
    return clauses


def extract_actions(
    notice_text: str, nlp: Language | None = None
) -> list[dict[str, str]]:
    """Extract actionable instructions and prohibited actions with source sentences."""
    validate_notice_text(notice_text)
    spacy_nlp = nlp if nlp is not None else load_spacy_model()
    sentences = split_sentences(notice_text, nlp=spacy_nlp)

    actions: list[dict[str, str]] = []
    seen_actions: set[str] = set()

    for sentence in sentences:
        if _COMPLETED_OR_EXEMPT_PATTERN.search(sentence):
            continue

        doc = spacy_nlp(sentence)
        sent_span = list(doc.sents)[0]

        # Handle explicit passive/nominal prohibitions without standard action verbs
        if re.search(r"\bstrictly\s+prohibited\b|\bnot\s+allowed\b|\bnot\s+permitted\b", sentence, re.IGNORECASE) and not any(
            tok.lemma_.lower() in _ACTION_VERBS for tok in doc
        ):
            phrase = _format_action_phrase(sentence)
            if phrase and phrase.lower() not in seen_actions:
                seen_actions.add(phrase.lower())
                actions.append(
                    {
                        "action": phrase,
                        "action_type": "prohibition",
                        "requirement_level": "prohibited",
                        "source_sentence": sentence,
                    }
                )
            continue

        extracted_clauses = _extract_clauses_from_sentence(sent_span)
        first_verb_start = extracted_clauses[0][0].idx - sent_span.start_char if extracted_clauses else 0
        leading_prefix = sentence[: max(0, first_verb_start)]
        for verb_tok, clause_text, has_modal in extracted_clauses:
            verb_lemma = _VERB_LEMMA_MAP.get(verb_tok.lemma_.lower(), verb_tok.lemma_.lower())
            is_prohibited = bool(
                _PROHIBITION_PATTERN.search(clause_text)
                or (
                    _PROHIBITION_PATTERN.search(sentence)
                    and any(ch.dep_ == "neg" for ch in verb_tok.children)
                )
            )
            # Also handle "Do not bring ..." where negation sits before verb
            if verb_tok.i > 0 and sent_span.doc[verb_tok.i - 1].text.lower() == "not":
                is_prohibited = True

            # Normalize "Students must not X" -> "Do not X" for clear student-facing phrasing
            if is_prohibited and re.match(r"^(?:must|should|shall)\s+not\b", clause_text, re.IGNORECASE):
                clause_text = re.sub(
                    r"^(?:must|should|shall)\s+not\b",
                    "Do not",
                    clause_text,
                    count=1,
                    flags=re.IGNORECASE,
                )

            action_phrase = _format_action_phrase(clause_text)
            if not action_phrase or len(action_phrase.split()) < 2:
                # Allow concise imperative if verb has clear context, otherwise include sentence context
                if not action_phrase:
                    continue

            req_context = (
                sentence
                if len(extracted_clauses) == 1
                else f"{leading_prefix} {clause_text}"
            )
            req_level = _detect_requirement_level(
                req_context,
                is_prohibited=is_prohibited,
                has_modal=has_modal,
            )
            action_type = _classify_action_type(verb_lemma, clause_text, is_prohibited)

            dedup_key = action_phrase.lower()
            if dedup_key not in seen_actions:
                seen_actions.add(dedup_key)
                actions.append(
                    {
                        "action": action_phrase,
                        "action_type": action_type,
                        "requirement_level": req_level,
                        "source_sentence": sentence,
                    }
                )

    return actions
