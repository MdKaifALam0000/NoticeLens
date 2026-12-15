# NoticeLens – NLP-Based Academic Notice Understanding and Action Extraction System

---

## Cover Page

**SIDDAGANGA INSTITUTE OF TECHNOLOGY, TUMAKURU – 572103**  
*(An Autonomous Institute affiliated to VTU, Belagavi, Approved by AICTE, New Delhi)*  
**Department of Computer Science and Engineering**

**MICRO-PROJECT REPORT**  
On  
**NoticeLens – NLP-Based Academic Notice Understanding and Action Extraction System**

Submitted in partial fulfillment of the requirements for the course  
**Natural Language Processing (Course Code: S7CCSI03)**  
**Semester: VII | Academic Year: 2026–27**

**Submitted by:**
- `[Student Name 1]` — `[USN 1]`
- `[Student Name 2]` — `[USN 2]`
- `[Student Name 3]` — `[USN 3]` *(remove row if 2-member team)*

**Under the Guidance of:**  
**Dr. Srinivasa K**  
Department of Computer Science and Engineering  
Siddaganga Institute of Technology, Tumakuru

*(Note: Institutional signatures, certificates, and approval blocks are intentionally omitted until formal faculty review.)*

---

## Abstract

Students in engineering institutions receive numerous academic circulars, placement alerts, examination timetables, assignment deadlines, workshop invitations, and scholarship notices through WhatsApp groups, emails, and campus portals. Because these notices are written as unstructured prose with varied date formats, conditional eligibility criteria, and embedded instructions, students frequently miss critical deadlines or overlook required documents.

**NoticeLens** addresses this challenge through a lightweight, explainable, completely offline Natural Language Processing (NLP) system that executes locally on a standard laptop CPU without paid APIs, external Large Language Models, cloud databases, or authentication barriers. The system uses a dual-representation architecture: normalized, negation-preserving, lemmatized text feeds TF-IDF unigram/bigram classifiers (`Multinomial Naive Bayes`, `Logistic Regression`, and `Linear SVM`) trained on a strictly group-isolated synthetic dataset of 600 notices (100 per category across six categories), while the original raw text preserves punctuation, capitalization, decimals, and URLs for spaCy Named Entity Recognition (`en_core_web_sm` augmented with campus location patterns), contextual deadline-versus-event disambiguation (`dateparser` in `Asia/Kolkata`), range-validated eligibility extraction, dependency-parsed student action checklist generation, and offline link extraction.

Using validation macro F1-score strictly for selection (`0.8099`), calibrated `Linear SVM` was selected, achieving `0.8333` test accuracy and `0.8297` macro F1 on 90 unseen-template notices (alongside `Logistic Regression` at `0.8556` accuracy and `0.8512` macro F1). Across 64 manually annotated evaluation notices, the proposed hybrid NLP extractor achieved an overall micro F1-score of **`0.9270`** (`Precision = 0.9293`, `Recall = 0.9246`), outperforming a simple keyword-based baseline (`F1 = 0.4229`). Wrapped in a responsive multi-page Streamlit web application with interactive action checklists, dataset exploration, evaluation dashboards, and in-memory JSON/CSV/ReportLab PDF exports, NoticeLens processes warmed-up notices in a mean time of **`142.97 ms`** (`median = 131.73 ms`, `p95 = 247.17 ms`) and passes all **95** automated Pytest unit, integration, PDF, and UI tests.

---

## Table of Contents

1. Introduction
2. Literature Survey
3. System Overview and Requirements
4. High-Level Design
5. Low-Level Design
6. Implementation
7. Testing and Evaluation
8. Deployment, Maintenance, Conclusion, and Team Plan
9. Bibliography

---

## Chapter 1: Introduction

### 1.1 Background
Academic communication in higher-education institutions relies heavily on semi-structured or free-form text announcements distributed across messaging groups, learning management systems, email lists, and notice boards. Unlike structured database entries, academic notices combine multiple intents inside short paragraphs—mixing event dates, registration cutoffs, branch/CGPA eligibility constraints, prohibited items, required certificates, and portal links.

### 1.2 Motivation
Although large cloud LLMs can summarize arbitrary text, relying on paid external APIs introduces recurring cost, internet dependency, latency, privacy concerns, and unexplainable hallucinations. For an undergraduate NLP micro-project (`S7CCSI03`), a classical ML + syntactic/rule-based hybrid NLP engine demonstrates transparent, deterministic, auditable language processing running completely locally.

### 1.3 Problem Statement
Students routinely miss deadlines, misread branch or CGPA eligibility rules, or overlook mandatory documents because academic notices arrive in unstructured, verbose text across fragmented channels. There is a need for a local, explainable NLP system that automatically categorizes notices and converts raw notice text into structured deadlines, event dates, eligibility constraints, actionable checklists, named entities, and downloadable reports.

### 1.4 Objectives
1. Classify academic notices into six predefined categories (`Placement`, `Examination`, `Assignment`, `Workshop`, `Scholarship`, `General Announcement`).
2. Extract named entities (`organizations`, `persons`, `dates`, `times`, `locations`, `monetary_amounts`).
3. Separate actionable deadlines from event dates using contextual cues and `Asia/Kolkata` resolution.
4. Extract and validate eligibility rules (`CGPA`, `percentage`, `batch`, `branches`, `semesters`, `degrees`, `backlogs`).
5. Identify student action instructions (with obligation levels and prohibited items) and required documents.
6. Extract HTTP/HTTPS registration URLs and email addresses offline.
7. Benchmark three traditional ML classifiers and compare hybrid extraction against a keyword baseline.
8. Deliver a local multi-page Streamlit dashboard with JSON, CSV, and ReportLab PDF exports.

### 1.5 Scope
NoticeLens targets **English text-based** academic notices (up to 20,000 characters) via both a CLI (`scripts/demo.py`) and a local Streamlit web application (`app.py`). Scanned PDF/image OCR, multilingual translation, authentication, and databases are intentionally outside Step 1–2 scope.

### 1.6 Organization of the Report
Chapter 2 surveys 15+ verified publications and identifies the research gap. Chapter 3 specifies functional and non-functional requirements. Chapters 4 and 5 cover high-level and low-level designs. Chapter 6 details module implementation. Chapter 7 reports experimental evaluation, baseline comparison, latency benchmarks, and test results. Chapter 8 covers deployment, maintenance, conclusions, and proposed team contributions, followed by numbered references in Chapter 9.

---

## Chapter 2: Literature Survey

### 2.1 Review of Relevant Publications

| Ref | Authors & Year | Title & Venue | Methodology & Findings | Limitations | Relevance to NoticeLens |
|---|---|---|---|---|---|
| [1] | Li et al. (2022) | *A Survey on Text Classification: From Traditional to Deep Learning*, *ACM TIST*, DOI `10.1145/3495162` | Compares TF-IDF linear models with deep networks; linear models stay fast and competitive on modest corpora | Deep transformers need GPUs and large datasets | Motivates Naive Bayes, Logistic Regression, and Linear SVM over TF-IDF |
| [2] | Rathi & Mustafi (2023) | *The importance of Term Weighting in semantic understanding of text*, *Multimedia Tools & Appl.*, DOI `10.1007/s11042-022-12538-3` | Surveys TF-IDF and sublinear weighting in Vector Space Models | Bag-of-words lacks syntactic structure | Supports `sublinear_tf=True` + n-grams for classification |
| [3] | Madatov et al. (2023) | *Dataset of Karakalpak language stop words*, *Data in Brief*, DOI `10.1016/j.dib.2023.109111` | Curates stop-word lists to reduce noise in small corpora | Generic stop-lists strip negations | Justifies preserving `not`, `no`, `never`, `without` in preprocessing |
| [4] | Li et al. (2022) | *A Survey on Deep Learning for Named Entity Recognition*, *IEEE TKDE*, DOI `10.1109/TKDE.2020.2981314` | Analyzes statistical/neural NER under domain shift | General NER misses domain-specific spans without annotation | Explains why `en_core_web_sm` needs campus venue rules |
| [5] | Ehrmann et al. (2023) | *Named Entity Recognition and Classification on Historical Documents: A Survey*, *ACM CSUR*, DOI `10.1145/3604931` | Evaluates hybrid statistical + lexical/regex NER under irregular text | Rules require manual domain tuning | Validates statistical NER + regex filtering in `entity_extractor.py` |
| [6] | Bharathi et al. (2024) | *A Hybrid Named Entity Recognition System for Aviation Text*, *EAI Endorsed Trans.*, DOI `10.4108/eetsis.4185` | Combines rule-based matching with spaCy pipelines for scarce domains | Domain-specific gazetteers | Mirrors NoticeLens campus facility augmentation over spaCy |
| [7] | Pai et al. (2024) | *A Survey on Open Information Extraction from Rule-based Model to Large Language Model*, *Findings EMNLP 2024*, DOI `10.18653/v1/2024.findings-emnlp.560` | Contrasts rule/dependency OpenIE with LLMs | Rule extractors miss extreme paraphrases | Supports deterministic, explainable CPU-only hybrid IE |
| [8] | Zhong & Cambria (2023) | *Time expression recognition and normalization: a survey*, *AI Review*, DOI `10.1007/s10462-023-10400-y` | Reviews TIMEX boundary detection and ISO normalization | Ambiguous DMY/MDY formats and vague idioms | Guides Indian DMY parsing and `Asia/Kolkata` reference anchoring |
| [9] | Sousa et al. (2023) | *Tieval: An Evaluation Framework for Temporal Information Extraction Systems*, *SIGIR '23*, DOI `10.1145/3539618.3591892` | Standardizes temporal extraction & ISO normalization scoring | Targets narrative news rather than short circulars | Guides normalized `(type, date, time)` evaluation tuples |
| [10] | Miller et al. (2023) | *End-to-End Clinical Temporal Information Extraction with Multi-Head Attention*, *BioNLP / ACL 2023*, DOI `10.18653/v1/2023.bionlp-1.28` | Models events, time expressions, and contextual temporal roles | Requires clinical transformers | Reinforces local clause-context distinction for deadlines vs. events |
| [11] | Pongpaichet et al. (2024) | *CAMELON: Crime Metadata Extraction and Spatiotemporal Visualization*, *IEEE Access*, DOI `10.1109/ACCESS.2024.3363879` | Couples classification, NER, and temporal/spatial attribute extraction | Multi-event disambiguation errors | Parallels NoticeLens's end-to-end structured dashboard pipeline |
| [12] | Nitschke et al. (2022) | *Rule-Based Event Extraction for Artificial Social Intelligence*, *PANDL / ACL 2022* | Benchmarks real-time rule-based event extraction | Lower recall on unseen metaphors | Supports fast, transparent sub-150 ms extraction |
| [13] | Cohen et al. (2021) | *Automatic Rephrasing of Transcripts-based Action Items*, *Findings ACL-IJCNLP 2021*, DOI `10.18653/v1/2021.findings-acl.253` | Extracts and normalizes imperative action directives | Conversational noise | Guides concise student-facing action phrasing |
| [14] | Abdulla et al. (2022) | *Automation of Minutes of Meeting using NLP*, *IEEE IC3IoT*, DOI `10.1109/IC3IOT53935.2022.9767933` | Pairs POS tags with action-verb rules | False positives without subject/negation filtering | Motivates NoticeLens dependency subject checks and prohibitions |
| [15] | Golia & Kalita (2023) | *Action-Item-Driven Summarization of Long Meeting Transcripts*, *ACM NLPIR 2023*, DOI `10.1145/3639233.3639253` | Summarizes long text around concrete action items and deadlines | Lacks academic eligibility schemas | Inspires NoticeLens checklist + deadline-first UI |

*(Detailed annotations and foundational citations [16]–[18] for Scikit-learn, NLTK, and spaCy are provided in `docs/literature_survey.md` and Chapter 9.)*

### 2.2 Research Gap and NoticeLens Contribution
Generic document classifiers output only a category label without extracting actionable attributes, while generic statistical NER fails on campus venues and simple keyword heuristics confuse event dates with deadlines or venues with eligible branches (`F1 = 0.4229` keyword baseline). NoticeLens bridges this gap by combining leak-free supervised notice classification with dependency-aware hybrid extraction (`F1 = 0.9270`), interactive action checklists, and offline ReportLab PDF reporting.

---

## Chapter 3: System Overview and Requirements

### 3.1 System Overview
NoticeLens comprises an offline Python NLP engine (`src/`), reproducible training/evaluation scripts (`scripts/`), and a four-page local Streamlit frontend (`app.py`, `pages/`, `ui/`).

### 3.2 Functional Requirements (`FR`)
- **FR01:** The system shall accept academic notice input via text box, built-in fictional sample selector, or UTF-8 `.txt` upload up to 20,000 characters.
- **FR02:** The system shall validate input type, non-empty content, encoding, and maximum length before processing.
- **FR03:** The system shall classify notices into six categories (`Placement`, `Examination`, `Assignment`, `Workshop`, `Scholarship`, `General Announcement`) and attach a confidence score with a low-confidence warning below `0.45`.
- **FR04:** The system shall extract named entities (`ORG`, `PERSON`, `DATE`, `TIME`, `GPE`/`LOC`/`FAC`, `MONEY`) supplemented by campus location rules.
- **FR05:** The system shall extract and distinguish actionable deadlines from event dates and resolve relative dates against an explicit reference date in `Asia/Kolkata`.
- **FR06:** The system shall flag passed and approaching (<24h) resolved deadlines without marking unresolved dates as expired.
- **FR07:** The system shall extract and range-validate eligibility criteria (`CGPA 0–10`, `percentage 0–100`, `batches`, `branches`, `semesters`, `degrees`, `backlogs`) without guessing missing fields.
- **FR08:** The system shall extract student action instructions with obligation levels, isolate prohibited instructions separately, and ignore completed/descriptive statements.
- **FR09:** The system shall extract canonical required documents, safe HTTP/HTTPS links, and email addresses offline.
- **FR10:** The system shall maintain interactive action checklist state per session without mutating underlying NLP extraction results.
- **FR11:** The system shall export notice analyses as downloadable JSON, CSV, and in-memory multi-page ReportLab PDF reports.
- **FR12:** The system shall display empirical model evaluation metrics, confusion matrices, extraction benchmarks, and dataset exploration views.

### 3.3 Non-Functional Requirements (`NFR`)
- **NFR01 (Offline Execution):** The system shall operate 100% locally without external APIs, cloud services, or databases.
- **NFR02 (Latency):** The system shall process typical warmed-up notices in under 500 ms on a standard laptop CPU (`142.97 ms` measured mean).
- **NFR03 (Caching):** The system shall load trained Scikit-learn and spaCy models once per Streamlit session via `st.cache_resource`.
- **NFR04 (Security):** The system shall escape HTML in user notice text and allow clickable rendering strictly for validated `http`/`https` URLs without auto-visiting external links.
- **NFR05 (Reproducibility):** The system shall seed dataset generation and model splits with `RANDOM_SEED = 42` and prevent template-group data leakage.
- **NFR06 (Reliability):** The system shall report actionable error messages for missing artifacts, invalid files, or malformed inputs without exposing raw stack traces.

### 3.4 Hardware & Software Requirements
- **Hardware:** Standard x86_64/ARM laptop CPU, >= 4 GB RAM (tested on 12-core AMD64 CPU, 15.33 GB RAM), ~500 MB free disk space.
- **Software:** Python 3.11+, `streamlit`, `scikit-learn`, `spacy` (`en_core_web_sm`), `nltk` (`stopwords`, `wordnet`, `omw-1.4`), `dateparser`, `pandas`, `numpy`, `matplotlib`, `reportlab`, `joblib`, `pytest`.

### 3.5 SDLC Methodology, Constraints & Assumptions
NoticeLens followed an **Iterative SDLC** across Step 1 (core NLP engine, dataset, model benchmarking, 64 unit/pipeline tests) and Step 2 (Streamlit UI, ReportLab PDF export, baseline comparison, latency benchmarking, charts, integration/AppTest verification). Key constraints include English-only prose input, synthetic training data, and no persistent database.

---

## Chapter 4: High-Level Design

NoticeLens adopts a four-layer local architecture:
1. **Presentation Layer (`app.py`, `pages/`, `ui/`):** Light-themed academic Streamlit UI handling sample loading, `.txt` uploads, interactive checklists, and chart dashboards.
2. **Orchestration & Validation Layer (`src/pipeline.py`, `src/utils.py`):** Loads cached artifacts once, enforces input bounds (`<= 20,000` chars), checks mixed-language scripts, and assembles structured JSON.
3. **NLP Processing Layer (`src/`):** Separates classification preprocessing (`src/preprocessing.py` -> `src/classifier.py`) from raw-text information extraction (`entity_extractor`, `deadline_extractor`, `eligibility_extractor`, `action_extractor`, `link_extractor`).
4. **Persistence & Export Layer (`models/`, `data/`, `results/`, `src/report_generator.py`):** Stores Joblib pipelines, synthetic/evaluation data, charts, and generates in-memory JSON, CSV, and ReportLab PDF reports.

Detailed Mermaid diagrams (System Architecture, Data Flow, Use Case, and Local Deployment) are documented in [`docs/architecture.md`](architecture.md).

---

## Chapter 5: Low-Level Design

### 5.1 Design Diagrams & Module Interfaces
UML Class, Sequence, Activity, and UI Session State diagrams are documented in [`docs/architecture.md`](architecture.md). Core module interfaces:
- `NoticeAnalyzer.analyze(notice_text: str, reference_date=None) -> dict`
- `predict_category(text: str, model=None, confidence_threshold=0.45, preprocessed_text=None) -> dict`
- `extract_entities(notice_text: str, nlp=None) -> dict`
- `extract_deadlines_and_events(notice_text: str, reference_date=None, nlp=None) -> dict`
- `extract_eligibility_with_warnings(notice_text: str) -> tuple[dict, list[str]]`
- `extract_actions(notice_text: str, nlp=None) -> list[dict]`
- `extract_links(notice_text: str) -> dict`
- `generate_pdf_report(analysis: dict, notice_text: str, score_label: str) -> bytes`
- `generate_csv_report(analysis: dict) -> bytes`

### 5.2 Core Pipeline Pseudocode

```text
ALGORITHM AnalyzeAcademicNotice(notice_text, reference_date)
1. Validate type(notice_text) == str, non-empty, length <= 20000
2. warnings <- CheckLanguageSupport(notice_text)
3. processed <- PreprocessText(notice_text)      // keep negations, lemmatize
4. category, confidence, clf_warn <- PredictCategory(processed)
5. entities <- ExtractEntities(notice_text)      // spaCy + campus location rules
6. deadlines, events, dt_warn <- ExtractDeadlinesAndEvents(notice_text, reference_date)
7. eligibility, el_warn <- ExtractEligibility(notice_text)
8. actions <- ExtractActions(notice_text)        // POS/DEP + prohibition check
9. docs <- ExtractRequiredDocuments(notice_text)
10. links, emails <- ExtractLinks(notice_text)
11. Merge warnings, compute elapsed_ms, return structured 12-key dictionary
```

### 5.3 Requirement Traceability Matrix (RTM)

| Req ID | Implementing Module(s) | Verification Test(s) | Status |
|---|---|---|---|
| FR01–FR02 | `app.py`, `src/utils.py` | `test_tc07`, `test_tc08`, `test_it18`, `test_app` | Verified |
| FR03 | `src/preprocessing.py`, `src/classifier.py` | `test_classifier.py`, `test_tc01`–`test_tc06` | Verified |
| FR04 | `src/entity_extractor.py` | `test_entity_extractor.py` | Verified |
| FR05–FR06 | `src/deadline_extractor.py`, `ui/components.py` | `test_deadline_extractor.py`, `test_app` | Verified |
| FR07 | `src/eligibility_extractor.py` | `test_eligibility_extractor.py`, `test_it14` | Verified |
| FR08–FR09 | `src/action_extractor.py`, `src/link_extractor.py` | `test_action_extractor.py`, `test_it09`, `test_it11` | Verified |
| FR10 | `ui/components.py`, `ui/session.py` | `test_action_checklist_updates_without_mutating_original_analysis` | Verified |
| FR11 | `src/report_generator.py`, `ui/components.py` | `test_report_generator.py`, `test_it15`–`test_it17` | Verified |
| FR12 | `pages/1_Model_Evaluation.py`, `pages/2_Dataset_Explorer.py` | `test_app.py`, `test_it20` | Verified |
| NFR01–NFR06 | `src/config.py`, `ui/session.py`, `scripts/benchmark.py` | `scripts/verify_project.py`, `scripts/benchmark.py` | Verified |

---

## Chapter 6: Implementation

Implementation covers:
- **Synthetic Corpus (`scripts/generate_dataset.py`):** 600 unique notices across 120 independently worded template groups (`P01`–`G20`), balanced at 100 notices per category (`seed=42`).
- **Leak-Free Training (`src/classifier.py`, `scripts/train_model.py`):** Splits by `template_group` (`420` train / `90` val / `90` test), fits `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)` exclusively on `X_train`, selects best model on validation macro F1 (`Linear SVM = 0.8099`), and calibrates probabilities via `CalibratedClassifierCV(cv=5, method="sigmoid")` on `X_train`.
- **Hybrid Extractors (`src/`):** spaCy `en_core_web_sm` handles NER and dependency parses; custom domain rules prevent false `ORG` matches on `CGPA`/`CSE`, prevent lowercase `"be"` from matching `"B.E."`, guard `%` boundaries against `"75% attendance"`, avoid substring collisions (`"fee"` in `"feedback"`), separate prohibited instructions (`do not`, `must not`) into `prohibited`, and skip completed/cancelled events.
- **Frontend & PDF (`app.py`, `pages/`, `ui/`, `src/report_generator.py`):** Streamlit light-mode multi-page UI with `st.cache_resource`, `on_click` Clear callback, HTML-escaped entity highlighting, and ReportLab `SimpleDocTemplate` multi-page PDF generation.

---

## Chapter 7: Testing and Evaluation

### 7.1 Classification Evaluation (90 Held-Out Unseen-Template Notices)

| Algorithm | Validation Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7141 | 0.7889 | 0.8214 | 0.7889 | 0.7771 |
| Logistic Regression | 0.7974 | 0.8556 | 0.8784 | 0.8556 | 0.8512 |
| **Linear SVM *(Selected)*** | **0.8099** | **0.8333** | **0.9167** | **0.8333** | **0.8297** |

Per-category test performance of selected `Linear SVM`: `Assignment` F1 = `1.0000`, `Workshop` F1 = `1.0000`, `Scholarship` F1 = `0.9655`, `Examination` F1 = `0.8462`, `Placement` F1 = `0.6667`, `General Announcement` F1 = `0.5000` (5-fold Platt sigmoid calibration shifted 10 generic *General Announcement* notices toward *Placement*, highlighting small-sample calibration trade-offs vs. uncalibrated `Logistic Regression` at `0.8512` test macro F1).

### 7.2 Information Extraction & Baseline Comparison (64 Manual Notices)

| Approach | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Keyword-based baseline | 0.4187 | 0.4271 | 0.4229 |
| **Proposed hybrid NLP approach** | **0.9293** | **0.9246** | **0.9270** |

Field-level proposed extraction metrics:
- Deadlines: `P = 0.8438`, `R = 0.8710`, `F1 = 0.8571`
- Event dates: `P = 0.7143`, `R = 0.7500`, `F1 = 0.7317`
- Eligibility: `P = 1.0000`, `R = 0.9836`, `F1 = 0.9917` (Single-field accuracy: CGPA `1.0000`, Percentage `0.9844`, Backlogs `1.0000`)
- Required actions: `P = 0.9400`, `R = 0.9038`, `F1 = 0.9216`
- Required documents: `P = 1.0000`, `R = 1.0000`, `F1 = 1.0000`
- Links: `P = 1.0000`, `R = 1.0000`, `F1 = 1.0000`

Representative failure cases documented in `results/extraction_metrics.json` include `EX33` (postponed sentence containing both superseded `16 Dec` and rescheduled `23 Dec`), `EX23` (`by 9:00 AM on 19 Dec` reporting time parsed as deadline cue), and `EX32` (*"will visit campus"* lacking explicit `placement`/`drive` keyword).

### 7.3 Performance Benchmark & Automated Testing
- **Latency (`scripts/benchmark.py`, 36 notices on Windows 11, 12-core AMD64 CPU, 15.33 GB RAM):** Model load `1138.03 ms`; warmed-up per-notice `mean = 142.97 ms`, `median = 131.73 ms`, `p95 = 247.17 ms`, `min = 59.04 ms`, `max = 277.77 ms` (Short mean `79.98 ms`, Medium `127.28 ms`, Long `221.64 ms`).
- **Pytest (`tests/`):** **95 executed, 95 passed, 0 failed** covering unit tests, 20 integration scenarios (`IT01`–`IT20`), ReportLab PDF inspection, and Streamlit `AppTest` UI workflows.
- **Generated Charts (`results/charts/` & `results/confusion_matrix.png`):** All 8 charts generated at `220 DPI` from measured outputs.

---

## Chapter 8: Deployment, Maintenance, Conclusion, and Team Plan

### 8.1 Local Deployment & Maintenance
NoticeLens deploys via a standard Python 3.11 `.venv` virtual environment (`pip install -r requirements.txt`, spaCy `en_core_web_sm`, NLTK `stopwords wordnet omw-1.4`) and starts locally via `python -m streamlit run app.py` (`http://localhost:8501`). See [`docs/deployment.md`](deployment.md) for regeneration and dependency maintenance instructions.

### 8.2 Conclusion & Future Work
NoticeLens demonstrates that combining classical TF-IDF supervised classification with spaCy NER, dependency parsing, and contextual rules solves real academic notice comprehension tasks locally in ~143 ms without cloud APIs. Future enhancements include curated real campus notice collection, OCR for scanned circulars, multilingual support, `.ics` calendar export, and fine-tuned lightweight transformers.

### 8.3 Proposed Team Contribution Plan *(Proposed Allocation Only)*
For three students: Student 1 (Dataset, preprocessing, classification), Student 2 (NER, deadline, eligibility, action extraction), Student 3 (Streamlit UI, PDF export, testing, docs). For two students: Student 1 (Dataset, preprocessing, classification, evaluation), Student 2 (IE modules, Streamlit UI, testing, docs). Documentation and viva are shared.

---

## Chapter 9: Bibliography

1. Li, Q., Peng, H., Li, J., Xia, C., Yang, R., Sun, L., Yu, P. S., & He, L. (2022). A Survey on Text Classification: From Traditional to Deep Learning. *ACM TIST*, 13(2), 1–41. DOI: `10.1145/3495162`
2. Rathi, R. N., & Mustafi, A. (2023). The importance of Term Weighting in semantic understanding of text: A review of techniques. *Multimedia Tools and Applications*, 82. DOI: `10.1007/s11042-022-12538-3`
3. Madatov, K., Bekchanov, S., & Vičič, J. (2023). Dataset of Karakalpak language stop words. *Data in Brief*, 109111. DOI: `10.1016/j.dib.2023.109111`
4. Li, J., Sun, A., Han, J., & Li, C. (2022). A Survey on Deep Learning for Named Entity Recognition. *IEEE TKDE*, 34(1), 50–70. DOI: `10.1109/TKDE.2020.2981314`
5. Ehrmann, M., Hamdi, A., Pontes, E. L., Romanello, M., & Doucet, A. (2023). Named Entity Recognition and Classification on Historical Documents: A Survey. *ACM Computing Surveys*, 56(2), 1–47. DOI: `10.1145/3604931`
6. Bharathi, A., Ramdin, R., Babu, P., Menon, V. K., Jayaramakrishnan, C., & Lakshmikumar, S. (2024). A Hybrid Named Entity Recognition System for Aviation Text. *EAI Endorsed Transactions on Scalable Information Systems*. DOI: `10.4108/eetsis.4185`
7. Pai, L., Gao, W., Dong, W., Ai, L., Gong, Z., Huang, S., et al. (2024). A Survey on Open Information Extraction from Rule-based Model to Large Language Model. *Findings of ACL: EMNLP 2024*. DOI: `10.18653/v1/2024.findings-emnlp.560`
8. Zhong, X., & Cambria, E. (2023). Time expression recognition and normalization: a survey. *Artificial Intelligence Review*, 56(9). DOI: `10.1007/s10462-023-10400-y`
9. Sousa, H., Campos, R., & Jorge, A. M. (2023). Tieval: An Evaluation Framework for Temporal Information Extraction Systems. *SIGIR '23*. DOI: `10.1145/3539618.3591892`
10. Miller, T., Bethard, S., Dligach, D., & Savova, G. (2023). End-to-End Clinical Temporal Information Extraction with Multi-Head Attention. *BioNLP / ACL 2023*. DOI: `10.18653/v1/2023.bionlp-1.28`
11. Pongpaichet, S., Sukosit, B., Duangtanawat, C., et al. (2024). CAMELON: A System for Crime Metadata Extraction and Spatiotemporal Visualization From Online News Articles. *IEEE Access*. DOI: `10.1109/ACCESS.2024.3363879`
12. Nitschke, R., Wang, Y., Chen, C., Pyarelal, A., & Sharp, R. (2022). Rule-Based Event Extraction for Artificial Social Intelligence. *PANDL / ACL 2022*. URL: `https://aclanthology.org/2022.pandl-1.9/`
13. Cohen, A. D., Kantor, A., Hilleli, S., & Kolman, E. (2021). Automatic Rephrasing of Transcripts-based Action Items. *Findings of ACL-IJCNLP 2021*. DOI: `10.18653/v1/2021.findings-acl.253`
14. Abdulla, M. F., Pawankumar, S., Guruprasath, M., & Jayaprakash, J. (2022). Automation of Minutes of Meeting (MoM) using Natural Language Processing (NLP). *IEEE IC3IoT 2022*. DOI: `10.1109/IC3IOT53935.2022.9767933`
15. Golia, L., & Kalita, J. (2023). Action-Item-Driven Summarization of Long Meeting Transcripts. *ACM NLPIR 2023*. DOI: `10.1145/3639233.3639253`
16. Frisoni, G., Moro, G., & Carbonaro, A. (2021). A Survey on Event Extraction for Natural Language Understanding: Riding the Biomedical Literature Wave. *IEEE Access*. DOI: `10.1109/ACCESS.2021.3130956`
17. Sachdeva, K., Maynez, J., & Siohan, O. (2021). Action Item Detection in Meetings Using Pretrained Transformers. *IEEE ASRU 2021*. DOI: `10.1109/ASRU51503.2021.9688167`
18. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
19. Bird, S., Loper, E., & Klein, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
20. Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020). *spaCy: Industrial-strength Natural Language Processing in Python*.
