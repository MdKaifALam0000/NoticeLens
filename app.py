"""NoticeLens main Streamlit application – Academic Notice Analyzer."""

from typing import Any

import streamlit as st

from src.config import MAX_INPUT_LENGTH
from ui.components import (
    render_actions_and_documents,
    render_deadlines_section,
    render_eligibility_section,
    render_entities_and_links,
    render_event_section,
    render_expanders_and_downloads,
    render_overview_cards,
    render_sidebar_branding,
)
from ui.session import (
    get_analyzer,
    get_confidence_score_label,
    init_session_state,
    load_demo_notices,
    reset_analysis_state,
)
from ui.styles import inject_styles


def _decode_uploaded_txt(uploaded_file: Any) -> tuple[str | None, str | None]:
    """Validate and decode an uploaded .txt notice file safely."""
    filename = str(getattr(uploaded_file, "name", "")).lower()
    if not filename.endswith(".txt"):
        return None, "Only plain-text (.txt) files are supported."

    raw_bytes: bytes = uploaded_file.getvalue()
    if not raw_bytes:
        return None, "Uploaded text file is empty."
    if b"\x00" in raw_bytes:
        return None, "Uploaded file appears to be binary rather than plain text."
    if len(raw_bytes) > MAX_INPUT_LENGTH * 4:
        return (
            None,
            f"Uploaded file is too large; maximum supported length is {MAX_INPUT_LENGTH:,} characters.",
        )

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return (
            None,
            "Unsupported text encoding. Please upload a valid UTF-8 encoded .txt file.",
        )

    if not decoded.strip():
        return None, "Uploaded file contains only whitespace."
    if len(decoded) > MAX_INPUT_LENGTH:
        return (
            None,
            f"Uploaded notice has {len(decoded):,} characters, exceeding the "
            f"{MAX_INPUT_LENGTH:,}-character limit.",
        )
    return decoded, None


def main() -> None:
    """Render the NoticeLens Academic Notice Analyzer main page."""
    st.set_page_config(
        page_title="NoticeLens – Academic Notice Analyzer",
        page_icon="📄",
        layout="wide",
    )
    inject_styles()
    init_session_state()
    render_sidebar_branding()

    st.title("NoticeLens – Academic Notice Analyzer")
    st.markdown(
        '<div class="nl-subtitle">Understand Academic Notices Instantly</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "NoticeLens converts unstructured academic notices from portals, emails, and "
        "student groups into structured categories, deadlines, eligibility rules, "
        "student actions, named entities, and downloadable reports."
    )

    demo_notices = load_demo_notices()
    demo_map = {item["label"]: item for item in demo_notices}

    # Sample loading & TXT file upload controls
    col_sample, col_load_btn, col_upload, col_ref_date = st.columns([2.2, 1.0, 2.0, 1.4])
    with col_sample:
        sample_labels = list(demo_map.keys()) if demo_map else ["Placement Notice"]
        selected_sample = st.selectbox(
            "Sample Academic Notices (Fictional Demonstration Data)",
            options=sample_labels,
            key="sample_selector",
        )
    with col_load_btn:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Load Sample", use_container_width=True):
            if selected_sample in demo_map:
                st.session_state["notice_text"] = demo_map[selected_sample]["notice_text"]
                st.session_state["input_error"] = None
                st.session_state["analysis_result"] = None
                st.session_state["action_checklist"] = {}
    with col_upload:
        uploaded = st.file_uploader(
            "Upload Notice (.txt only)",
            type=["txt"],
            help="Text-based notices only (UTF-8 .txt, max 20,000 characters).",
        )
        if uploaded is not None:
            file_token = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("last_uploaded_file") != file_token:
                decoded_text, upload_err = _decode_uploaded_txt(uploaded)
                st.session_state["last_uploaded_file"] = file_token
                if upload_err:
                    st.session_state["input_error"] = upload_err
                elif decoded_text is not None:
                    st.session_state["notice_text"] = decoded_text
                    st.session_state["input_error"] = None
                    st.session_state["analysis_result"] = None
                    st.session_state["action_checklist"] = {}
    with col_ref_date:
        ref_date = st.date_input(
            "Reference Date",
            key="reference_date",
            help="Used to resolve relative dates such as 'tomorrow' or 'next Monday' in Asia/Kolkata.",
        )

    if demo_map:
        st.caption(
            "Note: Built-in sample notices are fictional demonstration inputs for testing NoticeLens."
        )

    notice_input = st.text_area(
        "Academic Notice Text",
        key="notice_text",
        height=210,
        placeholder=(
            "Paste an academic notice here (e.g., placement circular, exam schedule, "
            "assignment deadline, workshop announcement, or scholarship notice)..."
        ),
    )

    char_count = len(notice_input)
    if char_count > MAX_INPUT_LENGTH:
        st.warning(
            f"Character count: {char_count:,} / {MAX_INPUT_LENGTH:,} (exceeds maximum allowed limit)"
        )
    else:
        st.caption(f"Characters entered: {char_count:,} / {MAX_INPUT_LENGTH:,}")

    btn_analyze, btn_clear, _ = st.columns([1.2, 1.0, 4.0])
    analyze_clicked = btn_analyze.button(
        "Analyze Notice", type="primary", use_container_width=True
    )
    btn_clear.button(
        "Clear",
        on_click=reset_analysis_state,
        use_container_width=True,
    )

    if st.session_state.get("input_error"):
        st.error(st.session_state["input_error"])

    if analyze_clicked:
        st.session_state["input_error"] = None
        if not notice_input or not notice_input.strip():
            st.session_state["analysis_result"] = None
            st.error("Please enter or load an academic notice before clicking Analyze Notice.")
            return
        if len(notice_input) > MAX_INPUT_LENGTH:
            st.session_state["analysis_result"] = None
            st.error(
                f"Notice exceeds the {MAX_INPUT_LENGTH:,}-character limit "
                f"(entered {len(notice_input):,} characters)."
            )
            return

        try:
            analyzer = get_analyzer()
            result = analyzer.analyze(notice_input, reference_date=ref_date)
            st.session_state["analysis_result"] = result
            st.session_state["analyzed_notice_text"] = notice_input
            st.session_state["analyzed_reference_date"] = ref_date
            st.session_state["action_checklist"] = {}
        except (FileNotFoundError, RuntimeError) as exc:
            st.error(
                f"Model or NLP dependency error: {exc}. "
                "Verify models are built with 'python -m scripts.train_model' and "
                "'python -m spacy download en_core_web_sm'."
            )
            return
        except (ValueError, TypeError) as exc:
            st.error(f"Input validation error: {exc}")
            return
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            st.error(f"Unexpected NLP processing error: {exc}")
            return

    analysis = st.session_state.get("analysis_result")
    if analysis is not None:
        try:
            analyzer = get_analyzer()
            score_label = get_confidence_score_label(analyzer)
        except Exception:
            score_label = "Probability"

        analyzed_text = st.session_state.get("analyzed_notice_text", notice_input)
        analyzed_ref = st.session_state.get("analyzed_reference_date", ref_date)

        st.divider()
        render_overview_cards(analysis, score_label=score_label)
        st.divider()
        render_deadlines_section(analysis.get("deadlines", []), analyzed_ref)
        st.divider()
        render_event_section(
            analysis.get("event_dates", []), analysis.get("entities", {})
        )
        st.divider()
        render_eligibility_section(analysis.get("eligibility", {}))
        st.divider()
        render_actions_and_documents(
            analysis.get("required_actions", []),
            analysis.get("required_documents", []),
        )
        st.divider()
        render_entities_and_links(
            analysis.get("entities", {}),
            analysis.get("links", []),
            analysis.get("email_addresses", []),
        )
        st.divider()
        render_expanders_and_downloads(
            analyzed_text, analysis, score_label=score_label
        )


if __name__ == "__main__":
    main()
