# NoticeLens System Architecture

This document presents the architectural design of **NoticeLens** (Complete Step 1 + Step 2 Local Application) using Mermaid diagrams tailored directly to the implemented system.

---

## 1. Layered & System Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Web UI (app.py, pages/, ui/)"] -->|"Raw Notice Text + Reference Date"| VAL["Input Validation & Language Check (src/utils.py)"]
    CLI["CLI Demo (scripts/demo.py)"] -->|"Raw Notice Text"| VAL
    VAL -->|"Valid Raw Text"| PIPE["NoticeAnalyzer Pipeline (src/pipeline.py)"]

    subgraph Classification["Classification Layer"]
        PREP["Text Preprocessing (src/preprocessing.py)"]
        TFIDF["TF-IDF Vectorizer (1-2 grams, max 5000)"]
        CLF["Trained Classifier (models/notice_classifier.joblib)"]
        PREP --> TFIDF --> CLF
    end

    subgraph Extraction["Information Extraction Layer (Original Text)"]
        NER["Named Entity Extractor (src/entity_extractor.py + spaCy)"]
        DEAD["Deadline & Event Extractor (src/deadline_extractor.py + dateparser)"]
        ELIG["Eligibility Extractor (src/eligibility_extractor.py + Regex)"]
        ACT["Action & Document Extractor (src/action_extractor.py + POS/DEP)"]
        LINK["Link & Email Extractor (src/link_extractor.py + Regex)"]
    end

    PIPE --> PREP
    PIPE --> NER
    PIPE --> DEAD
    PIPE --> ELIG
    PIPE --> ACT
    PIPE --> LINK

    CLF --> AGG["Structured JSON Assembler & Warning Aggregator"]
    NER --> AGG
    DEAD --> AGG
    ELIG --> AGG
    ACT --> AGG
    LINK --> AGG

    AGG --> DASH["Interactive Dashboard & Session Checklist"]
    AGG --> EXP["In-Memory Export Layer (src/report_generator.py)"]
    EXP --> JSONOUT["notice_analysis.json"]
    EXP --> CSVOUT["notice_analysis.csv"]
    EXP --> PDFOUT["notice_analysis_report.pdf (ReportLab)"]
```

---

## 2. Data Flow Diagram (DFD)

```mermaid
flowchart LR
    RawInput["Unstructured Academic Notice"] --> Check["Validate Type, Empty, Encoding & Length <= 20,000"]
    Check -->|"Original Text"| IE["Parallel Rule + Linguistic Extractors"]
    Check -->|"Normalized & Lemmatized Text"| Vec["TF-IDF Sparse Feature Vector"]

    Vec --> Model["Loaded ML Classifier"]
    Model -->|"Category & Confidence"| Merger["Structured Output Merger"]

    IE -->|"Organizations, Persons, Dates, Times, Locations, Money"| Merger
    IE -->|"Deadlines & Event Dates (ISO YYYY-MM-DD)"| Merger
    IE -->|"CGPA, %, Batches, Branches, Semesters, Degrees, Backlogs"| Merger
    IE -->|"Action Phrases, Levels, Documents"| Merger
    IE -->|"Safe HTTP/HTTPS Links & Emails"| Merger

    Merger --> FinalJSON["Dashboard Views & JSON / CSV / PDF Downloads"]
```

---

## 3. Use Case Diagram

```mermaid
flowchart LR
    Student(["Student / End User"])
    Faculty(["Faculty / Evaluator"])

    subgraph NoticeLens["NoticeLens Local System"]
        UC1["Analyze Raw / Uploaded TXT Notice"]
        UC2["Inspect Deadlines, Events & Eligibility"]
        UC3["Track Required Actions via Checklist"]
        UC4["Download JSON, CSV, or PDF Report"]
        UC5["Explore Model Evaluation & Confusion Matrix"]
        UC6["Browse & Search Synthetic Notice Dataset"]
    end

    Student --> UC1
    Student --> UC2
    Student --> UC3
    Student --> UC4
    Faculty --> UC1
    Faculty --> UC5
    Faculty --> UC6
```

---

## 4. UML Class & Module Diagram

```mermaid
classDiagram
    class NoticeAnalyzer {
        +Path model_path
        +str spacy_model_name
        +float confidence_threshold
        +Pipeline classifier
        +Language nlp
        +__init__(model_path, spacy_model_name, confidence_threshold)
        +analyze(notice_text, reference_date) dict
    }

    class PreprocessingModule {
        +normalize_text(text) str
        +tokenize_text(text) list~str~
        +remove_stopwords(tokens) list~str~
        +lemmatize_tokens(tokens) list~str~
        +preprocess_text(text) str
    }

    class ClassifierModule {
        +create_stratified_group_splits(df, seed) tuple
        +build_candidate_pipelines(seed) dict
        +train_models(...) dict
        +load_model(model_path) Pipeline
        +predict_category(text, model, confidence_threshold) dict
    }

    class ReportGenerator {
        +generate_csv_report(analysis) bytes
        +generate_pdf_report(analysis, notice_text, score_label) bytes
    }

    class StreamlitUI {
        +app.py
        +pages/1_Model_Evaluation.py
        +pages/2_Dataset_Explorer.py
        +pages/3_About_Project.py
    }

    NoticeAnalyzer --> PreprocessingModule : preprocesses text
    NoticeAnalyzer --> ClassifierModule : predicts category
    StreamlitUI --> NoticeAnalyzer : cached via st.cache_resource
    StreamlitUI --> ReportGenerator : exports CSV & PDF
```

---

## 5. Sequence Diagram

```mermaid
sequenceDiagram
    actor Student as Student
    participant UI as Streamlit (app.py)
    participant Cache as st.cache_resource
    participant Analyzer as NoticeAnalyzer
    participant Report as report_generator.py

    Student->>UI: Load sample / upload TXT / paste notice + Analyze
    UI->>Cache: get_analyzer()
    Cache-->>UI: Cached NoticeAnalyzer instance
    UI->>Analyzer: analyze(notice_text, reference_date)
    Analyzer-->>UI: Structured JSON dict
    UI-->>Student: Overview cards, deadlines, eligibility, checklist, entities, links
    Student->>UI: Click Download PDF Report
    UI->>Report: generate_pdf_report(analysis, notice_text)
    Report-->>UI: In-memory PDF bytes
    UI-->>Student: notice_analysis_report.pdf
```

---

## 6. Activity Diagram

```mermaid
flowchart TD
    Start(["Open NoticeLens App"]) --> Input["Enter Text, Load Sample, or Upload .txt"]
    Input --> Click["Click Analyze Notice"]
    Click --> Valid{"Valid Input <= 20,000 Chars?"}
    Valid -->|"No"| Err(["Show Validation Error"])
    Valid -->|"Yes"| Run["Run Cached NoticeAnalyzer Pipeline"]
    Run --> Render["Render Cards, Tables, Action Checklist & Safe Links"]
    Render --> Act{"User Action?"}
    Act -->|"Toggle Checklist"| UpdateState["Update st.session_state Checklist Only"]
    Act -->|"Download"| Export["Generate JSON / CSV / ReportLab PDF"]
    Act -->|"Clear"| Reset["Reset Input & Analysis via Callback"]
```

---

## 7. State Diagram (Notice Analyzer UI Session)

```mermaid
stateDiagram-v2
    [*] --> Idle : App Initialized
    Idle --> SampleLoaded : Load Sample / Upload TXT
    SampleLoaded --> Analyzing : Click Analyze Notice
    Idle --> Analyzing : Paste Notice + Click Analyze Notice
    Analyzing --> ValidationError : Empty / Binary / >20k Chars
    ValidationError --> Idle : Edit Input / Clear
    Analyzing --> ResultsDisplayed : NoticeAnalyzer Succeeds
    ResultsDisplayed --> ResultsDisplayed : Toggle Action Checklist / Download Report
    ResultsDisplayed --> Idle : Click Clear Callback
```

---

## 8. Deployment Diagram (Local Offline Execution)

```mermaid
flowchart TB
    subgraph Laptop["Student / Lab Laptop (Windows / Linux / macOS, CPU-Only)"]
        subgraph Venv["Python 3.11 Virtual Environment (.venv)"]
            ST["Streamlit Server (localhost:8501)"]
            NLP["NoticeAnalyzer Engine (spaCy + NLTK + Scikit-learn)"]
            PDF["ReportLab In-Memory PDF Generator"]
            ST --> NLP
            ST --> PDF
        end
        subgraph LocalFS["Local Project Directory"]
            MOD["models/notice_classifier.joblib"]
            DAT["data/raw/academic_notices.csv"]
            RES["results/*.json, *.csv, *.png"]
        end
        NLP --> MOD
        ST --> DAT
        ST --> RES
    end
    Browser["Local Web Browser (http://localhost:8501)"] -->|"HTTP Loopback"| ST
```
