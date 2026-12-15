"""Reusable dashboard UI rendering components for NoticeLens."""

from datetime import date, datetime
import html
import json
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.config import DEFAULT_TIMEZONE
from src.report_generator import generate_csv_report, generate_pdf_report
from ui.styles import highlight_entities_safely


def render_sidebar_branding() -> None:
    """Render concise NoticeLens branding and academic metadata in sidebar."""
    with st.sidebar:
        st.markdown("### NoticeLens")
        st.caption("Understand Academic Notices Instantly")
        st.markdown(
            "Local NLP engine for categorizing academic notices and extracting "
            "deadlines, eligibility, actions, entities, and links."
        )
        st.divider()
        st.caption(
            "SIT Tumakuru • CSE • S7CCSI03\n\n"
            "2026–27 Academic Micro-Project"
        )


def _compute_deadline_status(
    dl_date_str: str | None,
    dl_time_str: str | None,
    reference_date: date,
) -> str:
    """Determine deadline urgency relative to selected reference date in Asia/Kolkata."""
    if not dl_date_str:
        return "Unresolved date (verify manually)"

    tz = ZoneInfo(DEFAULT_TIMEZONE)
    try:
        dl_date = date.fromisoformat(dl_date_str)
    except ValueError:
        return "Unresolved date (verify manually)"

    if dl_time_str:
        try:
            hh, mm = (int(part) for part in dl_time_str.split(":")[:2])
            dl_dt = datetime(dl_date.year, dl_date.month, dl_date.day, hh, mm, tzinfo=tz)
        except ValueError:
            dl_dt = datetime(dl_date.year, dl_date.month, dl_date.day, 23, 59, tzinfo=tz)
    else:
        dl_dt = datetime(dl_date.year, dl_date.month, dl_date.day, 23, 59, tzinfo=tz)

    now_tz = datetime.now(tz)
    if reference_date == now_tz.date():
        ref_dt = now_tz
    else:
        ref_dt = datetime(
            reference_date.year, reference_date.month, reference_date.day, 9, 0, tzinfo=tz
        )

    diff_seconds = (dl_dt - ref_dt).total_seconds()
    if diff_seconds < 0:
        return "Passed"
    if diff_seconds <= 86400:
        return "Approaching (<24h)"
    return "Upcoming"


def _is_safe_http_url(url: str) -> bool:
    """Verify URL uses strictly http or https scheme with a valid host."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def render_overview_cards(analysis: dict[str, Any], score_label: str) -> None:
    """Render top-level KPI summary cards."""
    st.subheader("Analysis Overview")
    cols = st.columns(5)
    cols[0].metric("Category", analysis.get("category", "Unknown"))
    conf = analysis.get("confidence", 0.0)
    cols[1].metric(f"Confidence ({score_label})", f"{float(conf):.2%}")
    cols[2].metric("Deadlines", len(analysis.get("deadlines", [])))
    cols[3].metric("Required Actions", len(analysis.get("required_actions", [])))
    cols[4].metric("Processing Time", f"{analysis.get('processing_time_ms', 0.0):.2f} ms")

    for warning in analysis.get("warnings", []):
        st.warning(warning)


def render_deadlines_section(
    deadlines: list[dict[str, Any]], reference_date: date
) -> None:
    """Render extracted deadlines table with expiry and 24-hour urgency warnings."""
    st.subheader("Important Deadlines")
    if not deadlines:
        st.info("No explicit deadline found in this notice.")
        return

    rows: list[dict[str, str]] = []
    passed_count = 0
    approaching_count = 0

    for dl in deadlines:
        raw_date = dl.get("date")
        display_date = raw_date or dl.get("original_expression") or "Unresolved"
        display_time = dl.get("time") or "Not specified"
        status = _compute_deadline_status(raw_date, dl.get("time"), reference_date)
        if status == "Passed":
            passed_count += 1
        elif status == "Approaching (<24h)":
            approaching_count += 1

        rows.append(
            {
                "Deadline Type": str(dl.get("type", "deadline")).replace("_", " ").title(),
                "Date": str(display_date),
                "Time": str(display_time),
                "Status": status,
                "Source Sentence": str(dl.get("source_sentence", "")),
            }
        )

    if passed_count:
        st.error(
            f"{passed_count} deadline(s) have already passed relative to reference date {reference_date.isoformat()}."
        )
    if approaching_count:
        st.warning(
            f"{approaching_count} deadline(s) are approaching within 24 hours of {reference_date.isoformat()}."
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_event_section(
    event_dates: list[dict[str, Any]], entities: dict[str, list[str]]
) -> None:
    """Render event dates separately from deadlines alongside notice-level venues/orgs."""
    st.subheader("Event Information")
    orgs = entities.get("organizations", [])
    locs = entities.get("locations", [])

    col_left, col_right = st.columns([2, 1])
    with col_left:
        if event_dates:
            rows = [
                {
                    "Event Type": str(ev.get("type", "other")).replace("_", " ").title(),
                    "Event Date": str(ev.get("date") or ev.get("original_expression") or "Unresolved"),
                    "Event Time": str(ev.get("time") or "Not specified"),
                    "Source Sentence": str(ev.get("source_sentence", "")),
                }
                for ev in event_dates
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No explicit event dates found in this notice.")

    with col_right:
        st.markdown("**Organizations Mentioned**")
        st.write(", ".join(orgs) if orgs else "Not specified")
        st.markdown("**Venues / Locations Mentioned**")
        st.write(", ".join(locs) if locs else "Not specified")


def render_eligibility_section(eligibility: dict[str, Any]) -> None:
    """Render extracted eligibility criteria with explicit 'Not specified' defaults."""
    st.subheader("Eligibility Criteria")
    backlogs = eligibility.get("active_backlogs_allowed")
    if backlogs is True:
        backlog_text = "Allowed (within specified limit)"
    elif backlogs is False:
        backlog_text = "No active backlogs allowed"
    else:
        backlog_text = "Not specified"

    min_cgpa = eligibility.get("minimum_cgpa")
    min_pct = eligibility.get("minimum_percentage")
    branches = eligibility.get("eligible_branches", [])
    batches = eligibility.get("graduation_batches", [])
    semesters = eligibility.get("eligible_semesters", [])
    degrees = eligibility.get("degree_requirements", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Minimum CGPA", str(min_cgpa) if min_cgpa is not None else "Not specified")
    c2.metric("Minimum Percentage", f"{min_pct}%" if min_pct is not None else "Not specified")
    c3.metric("Graduation Batch", ", ".join(str(b) for b in batches) if batches else "Not specified")
    c4.metric("Backlogs", backlog_text)

    details_df = pd.DataFrame(
        [
            {
                "Criterion": "Eligible Branches",
                "Value": ", ".join(branches) if branches else "Not specified",
            },
            {
                "Criterion": "Eligible Semesters",
                "Value": ", ".join(f"Sem {s}" for s in semesters) if semesters else "Not specified",
            },
            {
                "Criterion": "Degree Requirements",
                "Value": ", ".join(degrees) if degrees else "Not specified",
            },
        ]
    )
    st.dataframe(details_df, use_container_width=True, hide_index=True)


def render_actions_and_documents(
    required_actions: list[dict[str, Any]],
    required_documents: list[str],
) -> None:
    """Render interactive student action checklist, prohibited actions, and documents."""
    col_act, col_doc = st.columns([3, 2])

    with col_act:
        st.subheader("Required Actions Checklist")
        positive_actions = [
            (idx, act)
            for idx, act in enumerate(required_actions)
            if act.get("requirement_level") != "prohibited"
        ]
        prohibited_actions = [
            act
            for act in required_actions
            if act.get("requirement_level") == "prohibited"
        ]

        if positive_actions:
            checklist_state: dict[int, bool] = st.session_state.setdefault(
                "action_checklist", {}
            )
            for idx, act in positive_actions:
                label = (
                    f"{act.get('action', '')} "
                    f"[{str(act.get('requirement_level', 'instruction')).title()}]"
                )
                checked = st.checkbox(
                    label,
                    value=bool(checklist_state.get(idx, False)),
                    key=f"action_chk_{idx}",
                )
                checklist_state[idx] = checked
        else:
            st.info("No actionable student instructions extracted.")

        if prohibited_actions:
            st.markdown("**Prohibited Actions / Restrictions**")
            for act in prohibited_actions:
                st.error(f"Prohibited: {act.get('action', '')}")

    with col_doc:
        st.subheader("Required Documents")
        if required_documents:
            for doc in required_documents:
                st.markdown(f"- **{doc}**")
        else:
            st.info("No specific documents mentioned in this notice.")


def render_entities_and_links(
    entities: dict[str, list[str]],
    links: list[str],
    email_addresses: list[str],
) -> None:
    """Render extracted named entities table and safe HTTP/HTTPS links."""
    col_ent, col_lnk = st.columns(2)

    with col_ent:
        st.subheader("Named Entities")
        label_map = {
            "organizations": "Organization",
            "persons": "Person",
            "dates": "Date",
            "times": "Time",
            "locations": "Location / Facility",
            "monetary_amounts": "Monetary Amount",
        }
        rows = [
            {"Entity": val, "Entity Type": ent_label}
            for key, ent_label in label_map.items()
            for val in entities.get(key, [])
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No named entities extracted.")

    with col_lnk:
        st.subheader("Registration Links & Contact Details")
        if links:
            st.markdown("**Extracted URLs**")
            for url in links:
                if _is_safe_http_url(url):
                    safe_url = html.escape(url, quote=True)
                    st.markdown(f"- [{html.escape(url)}]({safe_url})")
                else:
                    st.text(f"- {url} (non-HTTP link, displayed as plain text)")
        else:
            st.info("No links found in this notice.")

        if email_addresses:
            st.markdown("**Email Addresses**")
            for email in email_addresses:
                st.code(email, language=None)
        else:
            st.caption("No email addresses found.")


def render_expanders_and_downloads(
    notice_text: str,
    analysis: dict[str, Any],
    score_label: str,
) -> None:
    """Render original highlighted notice, raw JSON, and JSON/CSV/PDF downloads."""
    with st.expander("Original Notice (Entity Highlighted)", expanded=False):
        highlighted_html = highlight_entities_safely(
            notice_text, analysis.get("entities", {})
        )
        st.markdown(
            f'<div class="nl-notice-box">{highlighted_html}</div>',
            unsafe_allow_html=True,
        )

    with st.expander("Raw JSON Output", expanded=False):
        st.json(analysis)

    st.subheader("Download Notice Analysis")
    d1, d2, d3 = st.columns(3)

    json_bytes = json.dumps(analysis, indent=2, ensure_ascii=False).encode("utf-8")
    csv_bytes = generate_csv_report(analysis)
    try:
        pdf_bytes = generate_pdf_report(analysis, notice_text, score_label=score_label)
        pdf_error = None
    except Exception as exc:  # pragma: no cover - defensive UI handling
        pdf_bytes = b""
        pdf_error = str(exc)

    with d1:
        st.download_button(
            label="Download JSON",
            data=json_bytes,
            file_name="notice_analysis.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name="notice_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        if pdf_error:
            st.error(f"PDF generation failed: {pdf_error}")
        else:
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name="notice_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
