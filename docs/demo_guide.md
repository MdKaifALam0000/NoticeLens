# NoticeLens Live Demonstration Guide (5–7 Minutes)

Designed for ABL-1 / ABL-2 college demonstration and viva presentation (`S7CCSI03`, SIT Tumakuru).

---

## Timeline & Presentation Script

### Minute 1: Problem Statement & Motivation
- **Action:** Show the **NoticeLens – Academic Notice Analyzer** home page (`http://localhost:8501`).
- **Speaking Point:** *"Engineering students receive dozens of long, unstructured notices across WhatsApp, emails, and college portals. Important deadlines, CGPA cutoffs, required documents, and submission links get buried inside prose. NoticeLens solves this offline on a standard laptop CPU without using paid APIs or external LLMs."*

### Minute 2: Architecture & NLP Techniques
- **Action:** Briefly open **About Project** in the sidebar and scroll to **System Architecture** & **NLP Techniques**.
- **Speaking Point:** *"NoticeLens splits processing into two paths: preprocessed, lemmatized text with preserved negations feeds TF-IDF unigrams/bigrams into our ML classifier, while the original raw text feeds spaCy NER, contextual dateparser deadline extraction, range-validated eligibility regexes, and dependency-parsed student action extraction."*

### Minute 3: Live Placement Notice Walkthrough
- **Action:** Return to **Notice Analyzer**, select **Placement Notice**, click **Load Sample**, verify reference date `2026-12-13`, and click **Analyze Notice**.
- **Speaking Point:** *"Our pipeline classifies this as `Placement`, extracts `Amazon` and `Seminar Hall 2`, separates the drive date (`2026-12-22 10:00`) from the registration deadline (`2026-12-18 17:00`), validates eligibility (`CGPA >= 7.5`, `CSE/ISE/ECE`, `2027` batch, `No active backlogs`), creates an interactive student checklist, and safely surfaces `https://example.com/register`."*
- **Action:** Check off one item in the **Required Actions Checklist** to show session-state interactivity without mutating raw extraction.

### Minute 4: Handling Different Categories & Missing Fields
- **Action:** Select **Examination Notice** (or paste an **Assignment** / **General Announcement** notice), click **Load Sample**, and click **Analyze Notice**.
- **Speaking Point:** *"Notice that the examination notice extracts the exam date (`2026-12-28`), venue (`Room No. 304`), required `Hall ticket` and `College ID card`, cleanly displays `Not specified` for missing eligibility fields without inventing values, and isolates negative instructions (`Do not bring electronic devices or smartwatches`) into Prohibited Actions."*

### Minute 5: Model Evaluation & Confusion Matrix
- **Action:** Navigate to **Model Evaluation** in the sidebar.
- **Speaking Point:** *"We trained Multinomial Naive Bayes, Logistic Regression, and Linear SVM on 420 training notices with strict template-group isolation so zero phrasing templates leak between train, validation, and test splits. On validation macro F1 (`0.8099`), `Linear SVM` was selected; on the 90 held-out test notices, we report actual accuracy, precision, recall, F1, and the confusion matrix."*
- Scroll down to show **Information Extraction Evaluation** (`0.9270` overall micro F1 vs. `0.4229` for the simple keyword-based baseline across 64 manually annotated notices).

### Minute 6: JSON, CSV & ReportLab PDF Downloads
- **Action:** Return to **Notice Analyzer** (or keep results open), expand **Raw JSON Output**, and click **Download JSON**, **Download CSV**, and **Download PDF Report**.
- **Speaking Point:** *"Students and portals can export structured JSON, flattened CSV rows, or a multi-page ReportLab PDF report generated completely in memory."*

### Minute 7: Novelty, Limitations & Future Scope
- **Action:** Open **Dataset Explorer** briefly to highlight the 600 balanced synthetic notices (`100` per category) and summarize limitations.
- **Speaking Point:** *"Our current limitations are English-only text support, a synthetic training corpus, and rule limits on complex rescheduled date pairs. Future enhancements include real-world notice collection, OCR for scanned circulars, multilingual support, and `.ics` calendar export."*

---

## Proposed Team Contribution Plans *(Proposed Allocation Only)*

> *Note: The tables below represent proposed academic team divisions for two- or three-student project groups, not a record of actual individual contributions.*

### Proposed Plan for Three Students

| Member | Suggested Responsibilities |
|---|---|
| Student 1 | Dataset creation, text preprocessing, TF-IDF vectorization, classifier training & comparison |
| Student 2 | Named Entity Recognition, deadline/event extraction, eligibility & dependency-based action extraction |
| Student 3 | Streamlit multi-page UI, ReportLab PDF reporting, automated Pytest suite & documentation |

### Proposed Plan for Two Students

| Member | Suggested Responsibilities |
|---|---|
| Student 1 | Dataset generation, preprocessing, classification pipeline & model evaluation |
| Student 2 | Information extraction modules, Streamlit UI, PDF reports, integration testing & documentation |

*(Report writing, testing review, and viva demonstration are shared across all team members.)*
