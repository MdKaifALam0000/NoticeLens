# NoticeLens Application Screenshots

**Status:** Pending manual browser capture (Chrome DevTools remote debugging was not active in the local environment, so automated browser screenshots could not be captured; no fabricated mockups were substituted).

---

## Instructions to Capture the 11 Screenshots Manually

1. Activate the virtual environment and launch Streamlit from the project root:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m streamlit run app.py
   ```
2. Open `http://localhost:8501` in a local web browser (1280×800 or wider recommended).
3. Save the following PNG screenshots into `docs/screenshots/`:

| Filename | Page / View | Steps to Capture |
|---|---|---|
| `01_home_page.png` | Notice Analyzer (Home) | Capture initial home screen showing title, sidebar, sample selector, upload box, and empty notice editor. |
| `02_notice_input.png` | Notice Analyzer Input | Select **Placement Notice**, click **Load Sample**, and capture the populated notice input area. |
| `03_analysis_overview.png` | Analysis Overview | Click **Analyze Notice** and capture the 5 KPI overview cards (`Category`, `Confidence`, `Deadlines`, `Required Actions`, `Processing Time`). |
| `04_deadlines_and_events.png` | Deadlines & Events | Scroll to **Important Deadlines** and **Event Information** tables and capture both sections. |
| `05_eligibility_criteria.png` | Eligibility Criteria | Capture the **Eligibility Criteria** metrics and branch/semester/degree table. |
| `06_required_actions.png` | Actions & Documents | Capture the **Required Actions Checklist** (toggle one checkbox to show interactivity) and **Required Documents**. |
| `07_named_entities.png` | Entities, Links & Downloads | Capture **Named Entities**, **Registration Links & Contact Details**, and the JSON/CSV/PDF download buttons. |
| `08_model_comparison.png` | Model Evaluation | Open **Model Evaluation** in the sidebar and capture the evaluation overview, comparison table, and accuracy/PRF charts. |
| `09_confusion_matrix.png` | Confusion Matrix | Scroll to **Confusion Matrix** and **Per-Category Performance** on **Model Evaluation** and capture both. |
| `10_extraction_evaluation.png` | Extraction Evaluation | Scroll to **Information Extraction Evaluation** and **Keyword-Based Baseline vs Proposed Hybrid NLP Approach** and capture. |
| `11_dataset_explorer.png` | Dataset Explorer | Open **Dataset Explorer** in the sidebar and capture dataset metrics, category distribution chart, and table preview. |
