"""Session state management and Streamlit cached loaders for NoticeLens."""

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    BENCHMARK_RESULTS_PATH,
    CLASSIFICATION_METRICS_PATH,
    DEMO_NOTICES_PATH,
    EXTRACTION_METRICS_PATH,
    FILE_ENCODING,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    PROCESSED_DATASET_PATH,
    RAW_DATASET_PATH,
)
from src.pipeline import NoticeAnalyzer
from src.utils import read_json


def init_session_state() -> None:
    """Initialize Streamlit session state keys safely without resetting user work."""
    defaults: dict[str, Any] = {
        "notice_text": "",
        "reference_date": date(2026, 12, 13),
        "analysis_result": None,
        "analyzed_notice_text": "",
        "analyzed_reference_date": None,
        "action_checklist": {},
        "input_error": None,
        "last_uploaded_file": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_analysis_state() -> None:
    """Clear current notice text, analysis results, checklist, and errors."""
    st.session_state["notice_text"] = ""
    st.session_state["analysis_result"] = None
    st.session_state["analyzed_notice_text"] = ""
    st.session_state["analyzed_reference_date"] = None
    st.session_state["action_checklist"] = {}
    st.session_state["input_error"] = None


@st.cache_resource(show_spinner="Loading NLP classifier and spaCy model...")
def get_analyzer() -> NoticeAnalyzer:
    """Load and cache NoticeAnalyzer once per Streamlit server process."""
    return NoticeAnalyzer()


def get_confidence_score_label(analyzer: NoticeAnalyzer) -> str:
    """Return whether the loaded classifier emits probabilities or decision scores."""
    clf = getattr(analyzer, "classifier", None)
    if clf is not None and hasattr(clf, "predict_proba"):
        return "Calibrated Probability"
    return "Decision Score"


@st.cache_data
def load_demo_notices() -> list[dict[str, Any]]:
    """Load sample demonstration notices from JSON."""
    if not DEMO_NOTICES_PATH.exists():
        return []
    return list(read_json(DEMO_NOTICES_PATH))


@st.cache_data
def load_raw_dataset() -> pd.DataFrame | None:
    """Load raw academic notices dataset if available."""
    if not RAW_DATASET_PATH.exists():
        return None
    return pd.read_csv(RAW_DATASET_PATH, encoding=FILE_ENCODING)


@st.cache_data
def load_processed_dataset() -> pd.DataFrame | None:
    """Load preprocessed academic notices dataset if available."""
    if not PROCESSED_DATASET_PATH.exists():
        return None
    return pd.read_csv(PROCESSED_DATASET_PATH, encoding=FILE_ENCODING)


@st.cache_data
def load_model_metadata() -> dict[str, Any] | None:
    """Load saved classifier metadata JSON if available."""
    if not MODEL_METADATA_PATH.exists():
        return None
    return dict(read_json(MODEL_METADATA_PATH))


@st.cache_data
def load_classification_metrics() -> dict[str, Any] | None:
    """Load held-out classification evaluation metrics if available."""
    if not CLASSIFICATION_METRICS_PATH.exists():
        return None
    return dict(read_json(CLASSIFICATION_METRICS_PATH))


@st.cache_data
def load_extraction_metrics() -> dict[str, Any] | None:
    """Load information extraction benchmark metrics if available."""
    if not EXTRACTION_METRICS_PATH.exists():
        return None
    return dict(read_json(EXTRACTION_METRICS_PATH))


@st.cache_data
def load_model_comparison_df() -> pd.DataFrame | None:
    """Load model comparison table CSV if available."""
    if not MODEL_COMPARISON_PATH.exists():
        return None
    return pd.read_csv(MODEL_COMPARISON_PATH, encoding=FILE_ENCODING)


@st.cache_data
def load_benchmark_results() -> dict[str, Any] | None:
    """Load runtime performance benchmark results if available."""
    if not BENCHMARK_RESULTS_PATH.exists():
        return None
    return dict(read_json(BENCHMARK_RESULTS_PATH))
