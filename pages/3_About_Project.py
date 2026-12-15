"""About Project page for NoticeLens."""

import streamlit as st

from ui.components import render_sidebar_branding
from ui.styles import inject_styles


def main() -> None:
    """Render project metadata, NLP methodology, architecture, limitations, and future scope."""
    st.set_page_config(
        page_title="About Project – NoticeLens",
        page_icon="ℹ️",
        layout="wide",
    )
    inject_styles()
    render_sidebar_branding()

    st.title("About NoticeLens")
    st.caption(
        "NLP-Based Academic Notice Understanding and Action Extraction System"
    )

    st.subheader("Project Information")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
- **Project Title:** NoticeLens – NLP-Based Academic Notice Understanding and Action Extraction System
- **Institution:** Siddaganga Institute of Technology, Tumakuru
- **Department:** Computer Science and Engineering
- **Semester:** VII (Academic Year 2026–27)
            """
        )
    with col2:
        st.markdown(
            """
- **Course:** Natural Language Processing
- **Course Code:** S7CCSI03
- **Faculty:** Dr. Srinivasa K
- **Execution Mode:** 100% Local CPU (No paid APIs, external LLMs, or cloud databases)
            """
        )

    st.subheader("Problem Statement & Objectives")
    st.write(
        "Students regularly receive lengthy, unstructured academic notices across WhatsApp groups, "
        "emails, and college portals containing buried deadlines, CGPA thresholds, branch restrictions, "
        "and submission rules. NoticeLens automatically classifies notices, separates event dates from "
        "deadlines, extracts eligibility criteria, identifies student actions and required documents, "
        "recognizes named entities, extracts registration links, and exports structured JSON, CSV, and PDF reports."
    )

    st.subheader("NLP Techniques Implemented")
    st.markdown(
        """
- **Tokenization & Text Normalization:** Deterministic regex word tokenization preserving decimal CGPAs alongside contraction expansion and case normalization.
- **Stop-Word Removal:** NLTK English stop-word filtering while preserving negation words (`not`, `no`, `never`, `without`).
- **Lemmatization:** WordNet lemmatization reducing inflections (`notices` -> `notice`, `submitted` -> `submit`) for classification.
- **TF-IDF Feature Extraction:** Unigram and bigram (`ngram_range=(1, 2)`) sublinear TF-IDF vectors (`max_features=5000`) fitted strictly on training data.
- **Text Classification:** Comparison of Multinomial Naive Bayes, Logistic Regression, and calibrated Linear SVM using validation macro F1-score.
- **Named Entity Recognition (NER):** spaCy `en_core_web_sm` (`ORG`, `PERSON`, `DATE`, `TIME`, `GPE`, `LOC`, `FAC`, `MONEY`) augmented with campus location rules.
- **POS Tagging & Dependency Parsing:** Isolates imperative/modal verbs, splits coordinated multi-action sentences, preserves prohibitions, and skips completed/descriptive statements.
- **Regular Expressions & Contextual Parsing:** Extracts deadlines vs. events (`dateparser` in `Asia/Kolkata`), eligibility criteria, documents, URLs, and emails.
        """
    )

    st.subheader("System Architecture")
    st.code(
        """Academic Notice
       |
       v
Streamlit User Interface
       |
       v
NoticeAnalyzer Pipeline
       |
       +--> Text Preprocessing
       |          |
       |          v
       |    TF-IDF Vectorizer
       |          |
       |          v
       |    Notice Classification
       |
       +--> Named Entity Recognition
       |
       +--> Deadline and Event Extraction
       |
       +--> Eligibility Extraction
       |
       +--> Action Extraction
       |
       +--> Document and Link Extraction
       |
       v
Structured Analysis
       |
       v
Dashboard and Downloadable Reports""",
        language=None,
    )

    st.subheader("Proposed Novelty")
    st.write(
        "NoticeLens combines supervised academic notice classification with contextual "
        "deadline-versus-event disambiguation, academic eligibility rule validation, and "
        "dependency-parsed student action checklist extraction in an explainable local pipeline."
    )

    col_lim, col_fut = st.columns(2)
    with col_lim:
        st.subheader("Current Limitations")
        st.markdown(
            """
- Primarily supports English text-based notices.
- Trained on a synthetic dataset (600 notices).
- Rule-based extraction may miss unconventional phrasing.
- Statistical NER (`en_core_web_sm`) can occasionally misclassify course titles as organizations.
- Highly ambiguous or multi-date rescheduled sentences can be tricky.
- Limited validation on uncurated real institutional circulars.
            """
        )

    with col_fut:
        st.subheader("Future Scope (Not Implemented)")
        st.markdown(
            """
- Multilingual notice understanding.
- OCR extraction from scanned notice PDFs and images.
- Email and campus portal integration.
- Calendar (.ics) deadline export.
- Curated real-world institutional notice dataset collection.
- Transformer-based classification fine-tuning.
            """
        )


if __name__ == "__main__":
    main()
