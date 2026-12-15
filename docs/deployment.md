# NoticeLens Local Deployment & Maintenance Guide

NoticeLens is designed as a self-contained, CPU-only local application without external APIs, cloud services, or databases.

---

## 1. Local Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader stopwords wordnet omw-1.4
```

*(On Linux/macOS, activate with `source .venv/bin/activate` and run the same `python -m` commands.)*

---

## 2. Launching the Streamlit Web Application

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 3. Regenerating Dataset, Models, Metrics & Charts

To rebuild all artifacts deterministically (`RANDOM_SEED = 42`):

```powershell
python -m scripts.generate_dataset
python -m scripts.train_model
python -m scripts.evaluate_model
python -m scripts.benchmark
python -m scripts.generate_charts
```

---

## 4. Verification & Testing

```powershell
python -m pytest tests/ -v
python -m scripts.verify_project
```

---

## 5. Maintenance Guidelines

- **Adding New Notice Categories or Real Notices:** Add labeled notices with unique `template_group` tags to `data/raw/academic_notices.csv` (or update `scripts/generate_dataset.py`), update `CATEGORIES` in `src/config.py`, then re-run `train_model`, `evaluate_model`, and `generate_charts`.
- **Dependency Pinning:** Keep `numpy<2.0.0` paired with `pyarrow<19.0.0` and `spacy<3.8.0` as documented in `requirements.txt` to avoid NumPy ABI mismatches.
- **Safety & Offline Guarantee:** Never configure NoticeLens to fetch extracted URLs or invoke external network APIs.
