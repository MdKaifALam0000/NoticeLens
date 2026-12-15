"""Centralized configuration for the NoticeLens NLP system."""

from pathlib import Path

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EVALUATION_DATA_DIR: Path = DATA_DIR / "evaluation"
SAMPLES_DATA_DIR: Path = DATA_DIR / "samples"

RAW_DATASET_PATH: Path = RAW_DATA_DIR / "academic_notices.csv"
PROCESSED_DATASET_PATH: Path = PROCESSED_DATA_DIR / "processed_notices.csv"
EXTRACTION_TEST_CASES_PATH: Path = EVALUATION_DATA_DIR / "extraction_test_cases.json"
DEMO_NOTICES_PATH: Path = SAMPLES_DATA_DIR / "demo_notices.json"

MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_PATH: Path = MODELS_DIR / "notice_classifier.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHARTS_DIR: Path = RESULTS_DIR / "charts"
CLASSIFICATION_METRICS_PATH: Path = RESULTS_DIR / "classification_metrics.json"
EXTRACTION_METRICS_PATH: Path = RESULTS_DIR / "extraction_metrics.json"
MODEL_COMPARISON_PATH: Path = RESULTS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORT_PATH: Path = RESULTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH: Path = RESULTS_DIR / "confusion_matrix.png"
BENCHMARK_RESULTS_PATH: Path = RESULTS_DIR / "benchmark_results.json"
TEST_RESULTS_PATH: Path = RESULTS_DIR / "test_results.txt"
EVALUATION_SUMMARY_PATH: Path = RESULTS_DIR / "evaluation_summary.md"

DOCS_DIR: Path = PROJECT_ROOT / "docs"
SCREENSHOTS_DIR: Path = DOCS_DIR / "screenshots"

# Reproducibility and runtime limits
RANDOM_SEED: int = 42
MAX_INPUT_LENGTH: int = 20000
LOW_CONFIDENCE_THRESHOLD: float = 0.45
DEFAULT_TIMEZONE: str = "Asia/Kolkata"
SPACY_MODEL_NAME: str = "en_core_web_sm"
MODEL_VERSION: str = "1.0.0"
FILE_ENCODING: str = "utf-8"

# Notice categories
CATEGORIES: list[str] = [
    "Placement",
    "Examination",
    "Assignment",
    "Workshop",
    "Scholarship",
    "General Announcement",
]

# Dataset split configuration
SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# TF-IDF feature extraction parameters (as specified)
TFIDF_PARAMS: dict[str, object] = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 1,
    "sublinear_tf": True,
}

# Meaningful negation words preserved during stopword removal
NEGATION_WORDS: frozenset[str] = frozenset(
    {"not", "no", "never", "without", "nor", "neither"}
)

# Academic location patterns for supplementary rule-based entity extraction
ACADEMIC_LOCATION_PATTERNS: list[str] = [
    r"\b(?:Main\s+|Central\s+|Mini\s+)?Seminar\s+Hall(?:\s*[-#]?\s*[A-Za-z0-9]+)?\b",
    r"\b(?:Main\s+|College\s+|SIT\s+|Dr\.?\s*[A-Za-z.\s]+)?Auditorium(?:\s*[-#]?\s*[A-Za-z0-9]+)?\b",
    r"\b(?:[A-Za-z]+\s+)?Computer\s+Lab(?:\s*[-#]?\s*[A-Za-z0-9]+)?\b",
    r"\b(?:[A-Za-z]+\s+){0,2}Lab(?:oratory)?\s*[-#]?\s*[A-Za-z0-9]+\b",
    r"\b(?:Room|Hall|Class\s*Room|Lecture\s+Hall)\s*(?:No\.?|Number|#)?\s*[-:]?\s*[A-Za-z]?\d+[A-Za-z]?\b",
    r"\b(?:Training\s+and\s+)?Placement\s+Cell\b",
    r"\bPlacement\s+Office\b",
    r"\b(?:CSE|ISE|ECE|EEE|ME|Civil|Chemical|Biotech|MCA|MBA|Admin|Administrative)\s+(?:Department\s+)?(?:Block|Building|Wing|Hall)\b",
    r"\bDepartment\s+of\s+[A-Za-z\s&]+?(?=\s+(?:on|at|before|by|from|to|for|in|,|\.)|$)",
    r"\bCentral\s+Library\b",
    r"\bCollege\s+Library\b",
    r"\bExam(?:ination)?\s+(?:Cell|Section|Hall(?:\s*[A-Za-z0-9]+)?)\b",
    r"\bAcademic\s+(?:Block|Section|Cell)\b",
    r"\bConference\s+(?:Room|Hall)(?:\s*[-#]?\s*[A-Za-z0-9]+)?\b",
    r"\bInnovation\s+(?:Centre|Center|Lab)\b",
]

# Academic branches mapped to canonical codes
BRANCH_ALIASES: dict[str, list[str]] = {
    "CSE": [
        r"\bCSE\b",
        r"\bComputer\s+Science(?:\s+(?:and|&)\s+Engineering)?\b",
        r"\bCS\s*(?:&|and)?\s*E\b",
    ],
    "ISE": [
        r"\bISE\b",
        r"\bInformation\s+Science(?:\s+(?:and|&)\s+Engineering)?\b",
        r"\bIS\s*(?:&|and)?\s*E\b",
    ],
    "ECE": [
        r"\bECE\b",
        r"\bElectronics\s+(?:and|&)\s+Communication(?:\s+Engineering)?\b",
    ],
    "EEE": [
        r"\bEEE\b",
        r"\bElectrical\s+(?:and|&)\s+Electronics(?:\s+Engineering)?\b",
    ],
    "AIML": [
        r"\bAI\s*(?:&|and|/)\s*ML\b",
        r"\bAIML\b",
        r"\bArtificial\s+Intelligence\s+(?:and|&)\s+Machine\s+Learning\b",
    ],
    "AIDS": [
        r"\bAI\s*(?:&|and|/)\s*DS\b",
        r"\bAIDS\b",
        r"\bArtificial\s+Intelligence\s+(?:and|&)\s+Data\s+Science\b",
        r"\bData\s+Science\b",
    ],
    "ME": [
        r"\bME\b",
        r"\bMech(?:anical)?(?:\s+Engineering)?\b",
    ],
    "CV": [
        r"\bCV\b",
        r"\bCivil(?:\s+Engineering)?\b",
    ],
    "EIE": [
        r"\bEIE\b",
        r"\bElectronics\s+(?:and|&)\s+Instrumentation(?:\s+Engineering)?\b",
    ],
    "ETE": [
        r"\bETE\b",
        r"\bTCE\b",
        r"\bElectronics\s+(?:and|&)\s+Telecommunication(?:\s+Engineering)?\b",
        r"\bTelecommunication(?:\s+Engineering)?\b",
    ],
    "CH": [
        r"\bChemical\s+Engineering\b",
        r"\bCHE\b",
    ],
    "BT": [
        r"\bBiotechnology\b",
        r"\bBio[-\s]?Technology\b",
        r"\bBT\b",
    ],
    "IEM": [
        r"\bIEM\b",
        r"\bIndustrial\s+Engineering\s+(?:and|&)\s+Management\b",
    ],
}

# Degree requirement patterns mapped to canonical degree labels
DEGREE_PATTERNS: dict[str, str] = {
    "B.E.": r"(?:\bB\.?\s*E\.?|\bb\.e\.)",
    "B.Tech": r"\bB\.?\s*Tech\.?\b",
    "M.Tech": r"\bM\.?\s*Tech\.?\b",
    "MCA": r"\bM\.?\s*C\.?\s*A\.?\b",
    "MBA": r"\bM\.?\s*B\.?\s*A\.?\b",
    "B.Sc": r"\bB\.?\s*Sc\.?\b",
    "M.Sc": r"\bM\.?\s*Sc\.?\b",
}

# Required document patterns mapped to canonical labels
DOCUMENT_PATTERNS: dict[str, list[str]] = {
    "Resume": [r"\bresumes?\b", r"\bcv\b", r"\bcurriculum\s+vitae\b"],
    "College ID card": [
        r"\bcollege\s+id(?:\s+cards?)?\b",
        r"\bstudent\s+id(?:\s+cards?)?\b",
        r"\bid\s+cards?\b",
        r"\bidentity\s+cards?\b",
    ],
    "Hall ticket": [
        r"\bhall\s+tickets?\b",
        r"\badmit\s+cards?\b",
    ],
    "Aadhaar card": [r"\baadhaa?r(?:\s+cards?)?\b"],
    "Marksheets": [
        r"\bmark\s*sheets?\b",
        r"\bmarks\s+cards?\b",
        r"\bgrade\s+cards?\b",
        r"\btranscripts?\b",
        r"\bsemester\s+marks\b",
    ],
    "Certificates": [
        r"\bcertificates?\b",
        r"\bincome\s+certificate\b",
        r"\bcaste\s+certificate\b",
        r"\bbonafide\s+certificate\b",
        r"\bstudy\s+certificate\b",
    ],
    "Passport-size photographs": [
        r"\bpassport[-\s]?size\s+photo(?:graph)?s?\b",
        r"\bpassport\s+photos?\b",
        r"\brecent\s+photographs?\b",
    ],
    "Application forms": [
        r"\bapplication\s+forms?\b",
        r"\bregistration\s+forms?\b",
        r"\bscholarship\s+forms?\b",
    ],
}
