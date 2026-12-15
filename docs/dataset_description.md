# NoticeLens Dataset Description

> **Important Disclaimer:** All 600 classification notices in `data/raw/academic_notices.csv` and all 64 evaluation notices in `data/evaluation/extraction_test_cases.json` are **synthetic**. They were authored and generated for academic demonstration and benchmarking of NoticeLens (Course `S7CCSI03`, 2026–27) and do **not** represent actual collected college circulars or confidential institutional data.

---

## 1. Synthetic Classification Dataset Generation

The raw classification dataset (`data/raw/academic_notices.csv`) is generated deterministically by `scripts/generate_dataset.py` using `RANDOM_SEED = 42`.

To avoid generating repetitive near-duplicate sentences that only swap a company name or date, the generator defines **20 independently worded template groups per category** (**120 unique template groups** in total):

| Category | Template Groups | Notices Generated | Source Type |
|---|---|---:|---|
| Placement | `P01`–`P20` | 100 | `synthetic` |
| Examination | `E01`–`E20` | 100 | `synthetic` |
| Assignment | `A01`–`A20` | 100 | `synthetic` |
| Workshop | `W01`–`W20` | 100 | `synthetic` |
| Scholarship | `S01`–`S20` | 100 | `synthetic` |
| General Announcement | `G01`–`G20` | 100 | `synthetic` |
| **Total** | **120** | **600** | `synthetic` |

Exact duplicate notice texts are prevented during generation (`600` unique notices verified). The dataset varies across sentence structures (formal circulars, portal alerts, reminders, multi-sentence notices, negative rules), date formats (`18 December 2026`, `December 18, 2026`, `18/12/2026`, `05-01-2027`, `2026-12-20`), times (`5 PM`, `05:00 PM`, `17:00`), academic branches, CGPA/percentage rules, backlog limits, campus locations, required documents, URLs, and emails.

---

## 2. Dataset File Schemas

### 2.1 Raw Notices (`data/raw/academic_notices.csv`)
| Column | Description |
|---|---|
| `notice_id` | Unique identifier (`N001`–`N600`) |
| `notice_text` | Unstructured academic notice text (raw original representation) |
| `category` | Ground-truth class label (one of the 6 categories) |
| `template_group` | Phrasing group identifier (`P01`–`G20`) used for leak-free splitting |
| `source_type` | Always `synthetic` |

### 2.2 Preprocessed Notices (`data/processed/processed_notices.csv`)
Generated during `scripts/train_model.py`, adding a `processed_text` column containing the normalized, tokenized, stopword-filtered (with negations preserved), and lemmatized text representation used exclusively by TF-IDF classifiers.

### 2.3 Information Extraction Benchmark (`data/evaluation/extraction_test_cases.json`)
Contains **64 manually specified evaluation notices** (`EX01`–`EX64`) authored separately from the classifier training templates. Each entry records:
- `case_id`: Unique test case ID
- `reference_date`: Fixed anchor date (`2026-12-13` in `Asia/Kolkata`) for deterministic relative date verification
- `notice_text`: Notice text covering single/multiple deadlines, event vs. deadline separation, CGPA/percentage/batch/branch/semester/degree/backlog criteria, positive and prohibited actions, completed/cancelled statements, documents, links, and missing-field notices
- `expected`: Ground-truth structured fields (`deadlines`, `event_dates`, `eligibility`, `required_actions`, `required_documents`, `links`)

---

## 3. Data Splitting and Leakage Prevention

NoticeLens enforces **three strict anti-leakage safeguards** in `src/classifier.py`:

1. **Template-Group Isolation (`create_stratified_group_splits`):**  
   Within each category, the 20 template groups are shuffled using `RANDOM_SEED = 42` and partitioned by group into:
   - **Training set:** 14 groups/category × 6 = **420 notices (70.0%)**
   - **Validation set:** 3 groups/category × 6 = **90 notices (15.0%)**
   - **Testing set:** 3 groups/category × 6 = **90 notices (15.0%)**  
   No `template_group` appears in more than one split (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`), forcing models to generalize to unseen phrasing.
2. **Training-Only Vectorizer Fitting:**  
   `TfidfVectorizer` is fitted strictly inside the Scikit-learn `Pipeline` on `X_train` only. Validation and test texts never influence vocabulary selection or IDF weights.
3. **Validation-Only Model Selection:**  
   All three candidate classifiers are compared on the **validation split** using macro F1-score. The test set is evaluated strictly after selection without tuning hyperparameters against test performance.

---

## 4. Synthetic Data Limitations

- **Domain Coverage:** Real college WhatsApp forwards and PDF circulars often contain broken line wraps, regional slang, spelling mistakes, scanned OCR artifacts, tables, and ambiguous shorthand (`tmrw`, `sub`, `b/w`) not fully represented in clean synthetic English sentences.
- **Generalization Warning:** Classification metrics reported on the synthetic held-out partition reflect generalization across unseen synthetic template groups and **may not directly generalize to uncurated real-world college notices** without additional domain training examples.
- **Vocabulary Scope:** Only 600 notices (70 training examples per category) exist in Step 1, which limits robustness for rare phrasing or borderline categories such as *General Announcement* notices that share placement or campus vocabulary.
