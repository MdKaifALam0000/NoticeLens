# NoticeLens Implementation Details

This document describes the modular implementation of **NoticeLens** across backend NLP modules, Streamlit UI layers, report generation, and evaluation utilities.

---

## 1. Dataset Creation & Leakage-Free Splitting

`scripts/generate_dataset.py` builds 600 unique synthetic academic notices (100 per category across `Placement`, `Examination`, `Assignment`, `Workshop`, `Scholarship`, and `General Announcement`) using `RANDOM_SEED = 42` and 120 independently worded template groups (`P01`–`G20`).

`src/classifier.py` splits the dataset per category by `template_group` (`14` train / `3` validation / `3` test groups per category), yielding **420 training**, **90 validation**, and **90 testing** notices with zero shared templates across partitions.

---

## 2. Text Preprocessing & Dual Representation

`src/preprocessing.py` produces a normalized, tokenized, stopword-filtered, WordNet-lemmatized string strictly for TF-IDF classification while preserving meaningful negation terms (`not`, `no`, `never`, `without`, `nor`, `neither`):

```python
def preprocess_text(text: str) -> str:
    normalized = normalize_text(text)
    if not normalized:
        return ""
    tokens = tokenize_text(normalized)
    filtered = remove_stopwords(tokens)
    lemmatized = lemmatize_tokens(filtered)
    return " ".join(lemmatized)
```

Original raw text is preserved untouched for NER, temporal resolution, eligibility rules, action parsing, and link extraction.

---

## 3. TF-IDF Feature Extraction & Classifier Selection

`src/classifier.py` constructs Scikit-learn `Pipeline` objects pairing `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1, sublinear_tf=True)` with `MultinomialNB`, `LogisticRegression`, and `LinearSVC`. Vectorizers are fitted exclusively on `X_train`. Models are selected strictly on **validation macro F1-score** (`Linear SVM = 0.8099`), and `LinearSVC` is wrapped in `CalibratedClassifierCV(cv=5, method="sigmoid")` fitted on `X_train` to produce calibrated probabilities.

---

## 4. Named Entity Recognition (`src/entity_extractor.py`)

Combines spaCy `en_core_web_sm` (`ORG`, `PERSON`, `DATE`, `TIME`, `GPE`, `LOC`, `FAC`, `MONEY`) with academic location regex rules (`Seminar Hall`, `Auditorium`, `Computer Lab`, `Room No.`, `Placement Cell`, `Library`, department blocks) and Indian currency regexes (`Rs.`, `INR`, `₹`, `LPA`). Academic abbreviations (`CGPA`, `CSE`, `ISE`) and substrings of campus venues are filtered from `organizations`.

---

## 5. Deadline & Event Extraction (`src/deadline_extractor.py`)

Segments sentences, detects explicit, DMY numeric, ISO, and relative date mentions (`tomorrow`, `next Monday`, `before Friday`), attaches adjacent time expressions in 24-hour `HH:MM` format, and resolves relative dates against `reference_date` in `Asia/Kolkata`. Local clause-context regexes separate deadlines (`registration`, `assignment_submission`, `application`, `payment`, `submission`, `deadline`) from events (`placement`, `examination`, `workshop`, `other`), exclude cancelled dates with warnings, and preserve unresolved vague expressions (`end of this month`).

---

## 6. Eligibility Criteria Extraction (`src/eligibility_extractor.py`)

Extracts and validates:
- `minimum_cgpa` (`0.0–10.0`, out-of-range values trigger warnings)
- `minimum_percentage` (`0.0–100.0`, excluding attendance percentages like `75% attendance`)
- `graduation_batches` (strictly anchored to batch/graduating context so event years like `2026` are ignored)
- `eligible_branches` (extracted only in eligibility context, ignoring venue names like `CSE Seminar Hall` or organizer clauses)
- `eligible_semesters`, `degree_requirements` (case-safe `B.E.` matching), and `active_backlogs_allowed`.

---

## 7. Action, Document & Link Extraction

- `src/action_extractor.py` runs spaCy POS tagging and dependency parsing to split coordinated verb phrases, detect obligation levels (`required`, `recommended`, `requested`, `instruction`, `prohibited`), ignore past/completed/exempt clauses (`was conducted`, `need not apply`), ignore non-student descriptive subjects (`Infosys is a global leader`), and extract canonical documents (`Resume`, `College ID card`, `Aadhaar card`, `Marksheets`, `Certificates`, `Passport-size photographs`, `Application forms`, `Hall ticket`).
- `src/link_extractor.py` extracts HTTP/HTTPS/Google Forms URLs and emails offline while trimming trailing sentence punctuation.

---

## 8. Streamlit Integration & Report Generation

- `ui/session.py` caches `NoticeAnalyzer` once via `@st.cache_resource` and read-only evaluation/dataset files via `@st.cache_data`.
- `app.py` implements notice entry, sample loading (`data/samples/demo_notices.json`), UTF-8 `.txt` upload validation, `Clear` callback (`on_click=reset_analysis_state`), reference date selection, and `ui/components.py` renders overview metrics, deadline urgency indicators (`Passed` / `Approaching (<24h)` / `Upcoming`), interactive checklist state, safe HTML-escaped entity highlighting, and JSON/CSV/PDF downloads.
- `src/report_generator.py` builds in-memory multi-page PDF reports using ReportLab `SimpleDocTemplate`, wrapping table cells in `Paragraph` flowables and escaping XML characters cleanly.
