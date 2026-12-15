"""End-to-end project verification script for NoticeLens."""

import sys
from typing import Callable

from nltk.corpus import stopwords, wordnet
import pandas as pd

from src.config import (
    BENCHMARK_RESULTS_PATH,
    CATEGORIES,
    CHARTS_DIR,
    CLASSIFICATION_METRICS_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DEMO_NOTICES_PATH,
    DOCS_DIR,
    EVALUATION_SUMMARY_PATH,
    EXTRACTION_METRICS_PATH,
    EXTRACTION_TEST_CASES_PATH,
    FILE_ENCODING,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROCESSED_DATASET_PATH,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
)
from src.pipeline import NoticeAnalyzer
from src.preprocessing import preprocess_text
from src.report_generator import generate_csv_report, generate_pdf_report
from src.utils import load_spacy_model, read_json

EXPECTED_OUTPUT_KEYS = {
    "category",
    "confidence",
    "entities",
    "deadlines",
    "event_dates",
    "eligibility",
    "required_actions",
    "required_documents",
    "links",
    "email_addresses",
    "warnings",
    "processing_time_ms",
}

REQUIRED_CHARTS = [
    "category_distribution.png",
    "model_accuracy.png",
    "model_comparison.png",
    "per_category_f1.png",
    "extraction_performance.png",
    "baseline_comparison.png",
    "processing_time.png",
]

REQUIRED_DOCS = [
    "architecture.md",
    "algorithms.md",
    "dataset_description.md",
    "implementation.md",
    "testing.md",
    "deployment.md",
    "literature_survey.md",
    "report_content.md",
    "viva_questions.md",
    "demo_guide.md",
]

REQUIRED_APP_FILES = [
    "app.py",
    ".streamlit/config.toml",
    "pages/1_Model_Evaluation.py",
    "pages/2_Dataset_Explorer.py",
    "pages/3_About_Project.py",
    "ui/__init__.py",
    "ui/components.py",
    "ui/styles.py",
    "ui/charts.py",
    "ui/session.py",
    "src/report_generator.py",
]


def _check_dataset() -> tuple[bool, str]:
    if not RAW_DATASET_PATH.exists():
        return False, f"Missing {RAW_DATASET_PATH}"
    df = pd.read_csv(RAW_DATASET_PATH, encoding=FILE_ENCODING)
    if len(df) < 600:
        return False, f"Dataset has {len(df)} rows (< 600)"
    missing_cats = set(CATEGORIES) - set(df["category"].unique())
    if missing_cats:
        return False, f"Missing categories: {sorted(missing_cats)}"
    if not PROCESSED_DATASET_PATH.exists():
        return False, f"Missing {PROCESSED_DATASET_PATH}"
    if not EXTRACTION_TEST_CASES_PATH.exists() or not DEMO_NOTICES_PATH.exists():
        return False, "Missing evaluation or sample notice JSON"
    return True, f"{len(df)} notices across {len(CATEGORIES)} categories"


def _check_models_and_nlp_resources() -> tuple[bool, str]:
    if not MODEL_PATH.exists() or not MODEL_METADATA_PATH.exists():
        return False, "Missing trained classifier or model_metadata.json"
    load_spacy_model()
    _ = stopwords.words("english")
    _ = wordnet.synsets("notice")
    meta = read_json(MODEL_METADATA_PATH)
    return True, f"Selected model: {meta.get('selected_algorithm')}"


def _check_preprocessing() -> tuple[bool, str]:
    out = preprocess_text("Students must NOT miss submitting assignments before 5 PM.")
    if "not" not in out or "student" not in out:
        return False, f"Unexpected preprocessing output: {out!r}"
    return True, "Tokenization, negation preservation, and lemmatization verified"


def _check_pipeline_classification_ie_json() -> tuple[bool, str]:
    analyzer = NoticeAnalyzer()
    sample = (
        "Amazon will conduct a placement drive on 22 December 2026 at 10 AM in Seminar Hall 2. "
        "Students from CSE and ISE graduating in 2027 with minimum CGPA 7.5 and no active backlogs "
        "must register before 18 December 2026 at 5 PM via https://example.com/register. "
        "Bring your college ID card and updated resume."
    )
    res = analyzer.analyze(sample, reference_date="2026-12-13")
    if set(res.keys()) != EXPECTED_OUTPUT_KEYS:
        return False, f"Unexpected schema keys: {set(res.keys())}"
    if res["category"] != "Placement":
        return False, f"Expected Placement category, got {res['category']}"
    if not res["deadlines"] or not res["event_dates"]:
        return False, "Deadlines or event dates missing from sample analysis"
    if res["eligibility"]["minimum_cgpa"] != 7.5:
        return False, "Eligibility CGPA check failed"
    if not res["required_actions"] or not res["links"]:
        return False, "Actions or links missing from sample analysis"
    return True, f"Category={res['category']}, confidence={res['confidence']:.4f}"


def _check_pdf_and_csv() -> tuple[bool, str]:
    analyzer = NoticeAnalyzer()
    sample = "Submit NLP assignment before 18 December 2026 at 5 PM."
    res = analyzer.analyze(sample, reference_date="2026-12-13")
    pdf_bytes = generate_pdf_report(res, sample)
    csv_bytes = generate_csv_report(res)
    if not pdf_bytes.startswith(b"%PDF-") or len(pdf_bytes) < 500:
        return False, "Invalid PDF output"
    if b"field_type,value,source_sentence" not in csv_bytes:
        return False, "Invalid CSV output"
    return True, f"PDF={len(pdf_bytes)} bytes, CSV={len(csv_bytes)} bytes"


def _check_evaluation_artifacts() -> tuple[bool, str]:
    required_files = [
        CLASSIFICATION_METRICS_PATH,
        EXTRACTION_METRICS_PATH,
        MODEL_COMPARISON_PATH,
        CLASSIFICATION_REPORT_PATH,
        CONFUSION_MATRIX_PATH,
        BENCHMARK_RESULTS_PATH,
        EVALUATION_SUMMARY_PATH,
    ] + [CHARTS_DIR / chart for chart in REQUIRED_CHARTS]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required_files if not p.exists()]
    if missing:
        return False, f"Missing evaluation artifacts: {missing}"
    return True, f"All {len(required_files)} metrics, reports, and charts present"


def _check_application_structure() -> tuple[bool, str]:
    missing_app = [rel for rel in REQUIRED_APP_FILES if not (PROJECT_ROOT / rel).exists()]
    missing_docs = [doc for doc in REQUIRED_DOCS if not (DOCS_DIR / doc).exists()]
    if not (PROJECT_ROOT / "README.md").exists():
        missing_docs.append("README.md")
    if missing_app or missing_docs:
        return False, f"Missing app/docs files: {missing_app + missing_docs}"
    return True, f"{len(REQUIRED_APP_FILES)} app/UI files and {len(REQUIRED_DOCS) + 1} docs present"


def main() -> int:
    """Run all NoticeLens verification checks and return 0 if all pass."""
    checks: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
        ("Dataset availability", _check_dataset),
        ("Model & NLP resources", _check_models_and_nlp_resources),
        ("NLP preprocessing", _check_preprocessing),
        ("Classification, IE & JSON schema", _check_pipeline_classification_ie_json),
        ("PDF & CSV generation", _check_pdf_and_csv),
        ("Evaluation artifacts & charts", _check_evaluation_artifacts),
        ("Application & documentation structure", _check_application_structure),
    ]

    print("NoticeLens Project Verification")
    print("=" * 34)
    all_passed = True
    for label, check_fn in checks:
        try:
            ok, detail = check_fn()
        except Exception as exc:
            ok, detail = False, f"Exception: {exc}"
        tag = "[PASS]" if ok else "[FAIL]"
        print(f"{tag} {label} ({detail})")
        if not ok:
            all_passed = False

    status_text = "ALL CHECKS PASSED" if all_passed else "VERIFICATION FAILED"
    print(f"\nOverall Status: {status_text}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
