# NoticeLens – NLP-Based Academic Notice Understanding and Action Extraction System

**Institution:** Siddaganga Institute of Technology, Tumakuru  
**Department:** Computer Science and Engineering (Semester VII, 2026–27)  
**Course:** Natural Language Processing (`S7CCSI03`) | **Faculty:** Dr. Srinivasa K  
**Execution:** 100% Local CPU (Streamlit UI + CLI + ReportLab PDF Export, zero paid APIs or external LLMs)

---

## 1. Project Overview

NoticeLens transforms unstructured academic notices (from WhatsApp groups, emails, college portals, and placement cells) into structured categories, deadlines, event schedules, eligibility criteria, interactive student action checklists, required documents, named entities, registration links, and downloadable JSON/CSV/PDF reports.

---

## 2. Technology Stack

- **Language:** Python 3.11 (`3.11.9` verified)
- **Frontend & Export:** `Streamlit` (`1.68.0`), `ReportLab` (`4.5.1`)
- **NLP & ML:** `spaCy` (`en_core_web_sm`), `NLTK` (`stopwords`, `wordnet`, `omw-1.4`), `Scikit-learn`, `dateparser`, `re`, `Joblib`
- **Data, Charts & Testing:** `Pandas`, `NumPy` (`<2.0`), `PyArrow` (`<19.0`), `Matplotlib`, `Pytest`

---

## 3. Folder Structure

```text
NoticeLens/
├── app.py                              # Main Streamlit page (Notice Analyzer)
├── pages/
│   ├── 1_Model_Evaluation.py           # Classifier & IE benchmarking dashboard
│   ├── 2_Dataset_Explorer.py           # Dataset statistics, search, filter & download
│   └── 3_About_Project.py              # Course info, architecture, NLP methods & scope
├── ui/
│   ├── __init__.py
│   ├── components.py                   # Dashboard cards, tables, checklist & downloads
│   ├── styles.py                       # Light-mode CSS & safe HTML entity highlighting
│   ├── charts.py                       # Matplotlib visualizers for Streamlit
│   └── session.py                      # Session state, @st.cache_resource & @st.cache_data
├── src/
│   ├── __init__.py
│   ├── config.py                       # Centralized paths, parameters & patterns
│   ├── preprocessing.py                # Normalization, tokenization, negation-safe stopwords, lemmatization
│   ├── classifier.py                   # TF-IDF pipelines, group splits, validation model selection
│   ├── entity_extractor.py             # spaCy NER + campus location & currency rules
│   ├── deadline_extractor.py           # Contextual deadline vs. event parsing (Asia/Kolkata)
│   ├── eligibility_extractor.py        # CGPA, %, batches, branches, semesters, degrees, backlogs
│   ├── action_extractor.py             # POS/DEP multi-action & prohibition extraction + documents
│   ├── link_extractor.py               # Offline URL & email extraction
│   ├── pipeline.py                     # NoticeAnalyzer orchestrator class
│   ├── report_generator.py             # In-memory CSV & ReportLab multi-page PDF generator
│   └── utils.py                        # Validation, language warnings, sentence splitting
├── data/
│   ├── raw/academic_notices.csv        # 600 synthetic notices (100 per category)
│   ├── processed/processed_notices.csv # Preprocessed text for classification
│   ├── evaluation/extraction_test_cases.json # 64 manually annotated evaluation cases
│   └── samples/demo_notices.json       # 6 fictional demonstration notices for UI
├── models/
│   ├── notice_classifier.joblib
│   └── model_metadata.json
├── scripts/
│   ├── generate_dataset.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── benchmark.py
│   ├── generate_charts.py
│   ├── verify_project.py
│   └── demo.py
├── tests/                              # 95 unit, PDF, integration & Streamlit AppTest cases
├── results/
│   ├── classification_metrics.json
│   ├── extraction_metrics.json
│   ├── model_comparison.csv
│   ├── classification_report.txt
│   ├── benchmark_results.json
│   ├── test_results.txt
│   ├── evaluation_summary.md
│   ├── confusion_matrix.png
│   └── charts/                         # 7 additional >=200 DPI Matplotlib charts
├── docs/                               # Architecture, algorithms, literature, report, viva & demo guides
├── .streamlit/config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 4. Installation & Execution (Windows PowerShell)

Run all commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader stopwords wordnet omw-1.4
```

Run the pipeline, evaluation, benchmarks, tests, verification, and web app:

```powershell
python -m scripts.generate_dataset
python -m scripts.train_model
python -m scripts.evaluate_model
python -m scripts.benchmark
python -m scripts.generate_charts
python -m pytest tests/ -v
python -m scripts.verify_project
python -m streamlit run app.py
```

Open the local web app at **`http://localhost:8501`**.

For quick CLI analysis:

```powershell
python -m scripts.demo --text "Students must submit the NLP assignment before 18 December 2026 at 5 PM."
```

---

## 5. Measured Evaluation Results

### 5.1 Classification (Held-Out Test Set: 90 Unseen-Template Notices)

| Algorithm | Validation Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7141 | 0.7889 | 0.8214 | 0.7889 | 0.7771 |
| Logistic Regression | 0.7974 | 0.8556 | 0.8784 | 0.8556 | 0.8512 |
| **Linear SVM *(Selected)*** | **0.8099** | **0.8333** | **0.9167** | **0.8333** | **0.8297** |

### 5.2 Information Extraction & Baseline Comparison (64 Manual Notices)

| Approach | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Keyword-based baseline | 0.4187 | 0.4271 | 0.4229 |
| **Proposed hybrid NLP approach** | **0.9293** | **0.9246** | **0.9270** |

Field-level F1-scores (proposed hybrid NLP): Deadlines `0.8571`, Event dates `0.7317`, Eligibility `0.9917`, Required actions `0.9216`, Required documents `1.0000`, Links `1.0000`.

### 5.3 Inference Performance & Verification

- **Latency (`results/benchmark_results.json`, 36 notices):** Model load `1138.03 ms`; warmed-up per-notice `mean = 142.97 ms`, `median = 131.73 ms`, `p95 = 247.17 ms`.
- **Automated Tests:** **95 passed, 0 failed** (`tests/` covering preprocessing, classification, extractors, ReportLab PDF, integration `IT01`–`IT20`, and Streamlit `AppTest`).

---

## 6. Documentation & Screenshots

- Architecture Diagrams: [`docs/architecture.md`](docs/architecture.md)
- Algorithms Guide: [`docs/algorithms.md`](docs/algorithms.md)
- Dataset Description: [`docs/dataset_description.md`](docs/dataset_description.md)
- Implementation & Testing: [`docs/implementation.md`](docs/implementation.md), [`docs/testing.md`](docs/testing.md)
- Deployment Guide: [`docs/deployment.md`](docs/deployment.md)
- Literature Survey & Report Content: [`docs/literature_survey.md`](docs/literature_survey.md), [`docs/report_content.md`](docs/report_content.md)
- Viva Q&A & Live Demo Script: [`docs/viva_questions.md`](docs/viva_questions.md), [`docs/demo_guide.md`](docs/demo_guide.md)
- **Application Screenshots (`docs/screenshots/`):** Pending manual browser capture (Chrome DevTools remote debugging was unavailable in this session; see [`docs/screenshots/README.md`](docs/screenshots/README.md) for manual capture steps).
