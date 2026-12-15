# NoticeLens Testing and Validation Report

This document summarizes the automated testing, integration testing, Streamlit UI verification, PDF generation verification, and empirical benchmarking executed on NoticeLens.

---

## 1. Testing Environment

- **Language:** Python 3.11.9 (`.venv` virtual environment)
- **Operating System:** Windows 11 (`Windows-10-10.0.26300-SP0`)
- **Hardware:** 12 logical CPU cores (`AMD64`), 15.33 GB RAM, CPU-only execution
- **Test Runner:** `pytest 8.4.2` with Streamlit `AppTest`

---

## 2. Automated Test Suites (`tests/`)

| Test Module | Scope | Test Count | Status |
|---|---|---:|---|
| `tests/test_preprocessing.py` | Normalization, contractions, tokenization, negation-preserving stopwords, lemmatization, invalid inputs | 8 | Passed |
| `tests/test_classifier.py` | Dataset balance, anti-leakage splits, metadata schema, model predictions, confidence threshold warnings | 12 | Passed |
| `tests/test_entity_extractor.py` | Organizations, campus locations, currency, persons, deduplication, noise filtering | 6 | Passed |
| `tests/test_deadline_extractor.py` | Deadline vs. event separation, multiple deadlines, DMY/ISO/relative dates, cancellations, warnings | 12 | Passed |
| `tests/test_eligibility_extractor.py` | CGPA, percentage, batches vs. event years, gated branches, backlogs, degrees, invalid range warnings | 8 | Passed |
| `tests/test_action_extractor.py` | Multi-actions, obligation levels, prohibitions, documents, completed/descriptive exclusions, links/emails | 8 | Passed |
| `tests/test_pipeline.py` | End-to-end categories (`TC01`–`TC06`), empty/invalid/oversized (`TC07`–`TC08`), mixed language, no-metadata | 10 | Passed |
| `tests/test_report_generator.py` | PDF signature, stream text inspection, multipage long notices, missing fields/special chars, CSV export | 5 | Passed |
| `tests/test_integration.py` | Complete end-to-end integration matrix `IT01`–`IT20` (pipeline + uploads + downloads + missing artifacts) | 18 | Passed |
| `tests/test_app.py` | Streamlit `AppTest` for main page, sample loading, analyze, clear, checklist, evaluation/dataset/about pages | 8 | Passed |
| **Total** | | **95** | **95 Passed, 0 Failed** |

Full Pytest execution log is archived in [`results/test_results.txt`](../results/test_results.txt).

---

## 3. Classification Evaluation Summary (90 Held-Out Test Notices)

| Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7889 | 0.8214 | 0.7889 | 0.7771 |
| Logistic Regression | 0.8556 | 0.8784 | 0.8556 | 0.8512 |
| Linear SVM *(Selected via Val Macro F1 = 0.8099)* | 0.8333 | 0.9167 | 0.8333 | 0.8297 |

---

## 4. Information Extraction & Baseline Comparison (64 Manual Notices)

| Approach | Precision | Recall | F1-score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Keyword-based baseline | 0.4187 | 0.4271 | 0.4229 | 85 | 118 | 114 |
| Proposed hybrid NLP approach | 0.9293 | 0.9246 | 0.9270 | 184 | 14 | 15 |

Field-level proposed extraction F1-scores:
- Deadlines: `0.8571` (`P=0.8438`, `R=0.8710`)
- Event dates: `0.7317` (`P=0.7143`, `R=0.7500`)
- Eligibility: `0.9917` (`P=1.0000`, `R=0.9836`; CGPA exact accuracy `1.0000`, Percentage `0.9844`, Backlogs `1.0000`)
- Required actions: `0.9216` (`P=0.9400`, `R=0.9038`)
- Required documents: `1.0000`
- Links: `1.0000`

---

## 5. Inference Latency Benchmark (36 Warmed-Up Notices)

- Initial model loading: `1138.03 ms` (warm-up run: `6831.35 ms`)
- Overall warmed-up per-notice time: `min = 59.04 ms`, `mean = 142.97 ms`, `median = 131.73 ms`, `p95 = 247.17 ms`, `max = 277.77 ms`
- By length tier: Short `mean = 79.98 ms` (`p95 = 100.93 ms`), Medium `mean = 127.28 ms` (`p95 = 144.89 ms`), Long `mean = 221.64 ms` (`p95 = 266.93 ms`).
