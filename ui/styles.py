"""Minimal academic styling and safe HTML entity highlighting for NoticeLens."""

import html
import re
from typing import Any

import streamlit as st

_ENTITY_BADGE_COLORS: dict[str, tuple[str, str]] = {
    "organizations": ("#DBEAFE", "#1E3A8A"),
    "persons": ("#EDE9FE", "#4C1D95"),
    "dates": ("#DCFCE7", "#166534"),
    "times": ("#FEF3C7", "#92400E"),
    "locations": ("#E0E7FF", "#3730A3"),
    "monetary_amounts": ("#FCE7F3", "#9D174D"),
}


def inject_styles() -> None:
    """Apply lightweight, high-contrast academic dashboard CSS."""
    st.markdown(
        """
        <style>
        .nl-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .nl-subtitle {
            color: #475569;
            font-size: 1.02rem;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
        .nl-notice-box {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            line-height: 1.65;
            color: #0F172A;
            white-space: pre-wrap;
            font-size: 0.96rem;
        }
        .nl-badge {
            display: inline-block;
            padding: 0.12rem 0.45rem;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85em;
            margin: 0 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def highlight_entities_safely(
    notice_text: str, entities: dict[str, list[str]]
) -> str:
    """Safely escape untrusted notice text and highlight matched entity spans."""
    if not notice_text:
        return ""

    # Collect non-overlapping character spans for matched entities
    spans: list[tuple[int, int, str]] = []
    for ent_type, values in entities.items():
        if ent_type not in _ENTITY_BADGE_COLORS:
            continue
        for val in values:
            cleaned = str(val).strip()
            if not cleaned:
                continue
            for match in re.finditer(re.escape(cleaned), notice_text, re.IGNORECASE):
                spans.append((match.start(), match.end(), ent_type))

    # Prefer earlier and longer spans when overlaps occur
    spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    filtered_spans: list[tuple[int, int, str]] = []
    last_end = 0
    for start, end, ent_type in spans:
        if start >= last_end:
            filtered_spans.append((start, end, ent_type))
            last_end = end

    parts: list[str] = []
    cursor = 0
    for start, end, ent_type in filtered_spans:
        if start > cursor:
            parts.append(html.escape(notice_text[cursor:start]))
        bg, fg = _ENTITY_BADGE_COLORS[ent_type]
        label_short = ent_type.rstrip("s").upper()
        matched_html = html.escape(notice_text[start:end])
        parts.append(
            f'<mark style="background-color:{bg};color:{fg};padding:1px 4px;'
            f'border-radius:4px;font-weight:600;" title="{html.escape(label_short)}">'
            f"{matched_html}</mark>"
        )
        cursor = end

    if cursor < len(notice_text):
        parts.append(html.escape(notice_text[cursor:]))

    return "".join(parts).replace("\n", "<br/>")
