# NoticeLens Viva Questions & Answers (S7CCSI03)

Prepared for academic demonstration and viva based strictly on the implemented NoticeLens architecture and measured evaluation results.

---

### 1. What is NLP?
Natural Language Processing (NLP) is a subfield of Artificial Intelligence and Computational Linguistics that enables computers to analyze, normalize, parse, and extract structured meaning from human written or spoken language.

### 2. What problem does NoticeLens solve?
Students receive lengthy, unstructured academic notices across WhatsApp groups, emails, and college portals and frequently miss critical deadlines, CGPA cutoffs, required documents, or submission links. NoticeLens automatically classifies notices and extracts structured JSON, interactive checklists, and PDF/CSV reports.

### 3. Why did you select this project?
Academic notices are an everyday, high-impact student pain point that naturally combines multiple core syllabus topics—text preprocessing, TF-IDF classification, Named Entity Recognition, POS tagging, dependency parsing, and regex/temporal extraction—into a practical local application.

### 4. What is the novelty of the project?
NoticeLens combines supervised academic notice classification with contextual deadline-versus-event disambiguation, range-validated eligibility extraction with venue-branch filtering, and dependency-parsed student action checklists (separating required actions from prohibited instructions) in an explainable CPU-only pipeline.

### 5. What is tokenization?
Tokenization splits continuous text into discrete units called tokens (words, abbreviations, and numbers). NoticeLens uses NLTK's `RegexpTokenizer(r"[A-Za-z0-9]+(?:\.[0-9]+)?")` so decimal CGPA tokens like `7.5` remain intact without requiring extra `punkt_tab` downloads.

### 6. What is stop-word removal?
Stop-word removal filters out high-frequency grammatical words (`the`, `is`, `in`, `for`, `of`) that carry minimal category-discriminating value. In NoticeLens (`src/preprocessing.py`), meaningful negation words (`not`, `no`, `never`, `without`, `nor`, `neither`) are preserved because they invert meaning.

### 7. What is lemmatization?
Lemmatization maps inflected word forms to their valid dictionary base form (lemma) using NLTK's `WordNetLemmatizer` (for example, `students` -> `student`, `submitted` -> `submit`), unlike crude stemming which truncates suffixes into non-words.

### 8. What is TF-IDF?
TF-IDF (Term Frequency–Inverse Document Frequency) weights each term by how frequently it appears inside a notice (`sublinear_tf=True`: $1 + \log(\text{tf})$) multiplied by how rare that term is across training notices ($\log((1+N)/(1+\text{df}))+1$).

### 9. Why is TF-IDF used?
TF-IDF turns variable-length notices into fixed-size sparse numeric vectors (`max_features=5000`, unigrams + bigrams) that emphasize category-specific terms (`cgpa`, `hall ticket`, `scholarship`) while down-weighting shared words (`college`, `students`), running fast on a normal laptop CPU.

### 10. What is text classification?
Text classification is a supervised machine learning task that assigns an input document to one of a predefined set of categories—here `Placement`, `Examination`, `Assignment`, `Workshop`, `Scholarship`, or `General Announcement`.

### 11. What is Naive Bayes?
Multinomial Naive Bayes applies Bayes' theorem using word/n-gram frequency likelihoods while assuming conditional independence between features given the class label. It serves as our fast probabilistic baseline.

### 12. What is Logistic Regression?
Logistic Regression is a discriminative linear classifier that learns feature weights per category and outputs calibrated multi-class probabilities via the softmax function. On our held-out test set, it achieved `0.8556` accuracy and `0.8512` macro F1.

### 13. What is SVM?
A Support Vector Machine (`LinearSVC`) finds maximum-margin hyperplanes separating classes in high-dimensional sparse TF-IDF space. Because raw `LinearSVC` outputs decision distances rather than probabilities, NoticeLens calibrates it using `CalibratedClassifierCV(cv=5, method="sigmoid")` fitted strictly on training data.

### 14. Why were three models compared?
Comparing a generative baseline (`Multinomial Naive Bayes`), a probabilistic linear model (`Logistic Regression`), and a maximum-margin classifier (`Linear SVM`) demonstrates empirical benchmarking rather than choosing an algorithm blindly.

### 15. Which model performed best during validation?
`Linear SVM` achieved the highest validation macro F1-score (`0.8099`, accuracy `0.8111`), ahead of `Logistic Regression` (`0.7974`, accuracy `0.8000`) and `Multinomial Naive Bayes` (`0.7141`, accuracy `0.7222`), and was selected strictly on validation performance.

### 16. What is Named Entity Recognition?
Named Entity Recognition (NER) identifies real-world named spans in text (`ORG`, `PERSON`, `DATE`, `TIME`, `GPE`, `LOC`, `FAC`, `MONEY`). NoticeLens uses spaCy `en_core_web_sm` supplemented by regex patterns for campus venues (`Seminar Hall 2`, `Room No. 304`, `Placement Cell`) and Indian currency (`Rs.`, `INR`, `₹`, `LPA`).

### 17. What is POS tagging?
Part-of-Speech (POS) tagging labels each word's grammatical category (`VERB`, `NOUN`, `PROPN`, `AUX`, `ADJ`). `src/action_extractor.py` uses POS tags to locate student action verbs (`register`, `submit`, `bring`, `upload`) and sentence-initial imperatives.

### 18. What is dependency parsing?
Dependency parsing builds a grammatical tree connecting head verbs to subjects (`nsubj`, `nsubjpass`), auxiliaries (`must`, `should`), negations (`neg`), and coordinated clauses (`conj`). NoticeLens uses dependency parsing to split multi-action sentences, reject company-subject descriptions, and detect prohibitions.

### 19. What are regular expressions?
Regular expressions (regex) are formal string patterns used for deterministic matching of structured expressions such as CGPA (`7.5`), percentages (`65%`), Indian DMY dates (`18/12/2026`), times (`5 PM`), URLs (`https://...`), emails, and campus room numbers.

### 20. How are deadlines extracted?
`src/deadline_extractor.py` segments sentences, matches explicit and relative date expressions (`18 December 2026`, `18/12/2026`, `tomorrow`, `before Friday`), attaches local time expressions (`17:00`), resolves relative dates via `dateparser` against `reference_date` in `Asia/Kolkata`, and verifies local deadline keywords (`before`, `by`, `last date`, `deadline`, `closes on`).

### 21. How are event dates distinguished from deadlines?
NoticeLens inspects the local clause window preceding each date mention: deadline markers (`before`, `by`, `register before`, `last date`) map to `deadlines` (`registration`, `assignment_submission`, `application`, `payment`), whereas event markers (`conducted on`, `scheduled on`, `held on`, `starts on`) map to `event_dates` (`placement`, `examination`, `workshop`, `other`).

### 22. How is eligibility extracted?
`src/eligibility_extractor.py` matches and validates CGPA (`0–10`), percentage (`0–100`, excluding attendance percentages), graduation batches anchored to batch/graduate phrases (so event years like `2026` are ignored), semesters, degree requirements (case-safe `B.E.`, `B.Tech`, `M.Tech`, `MCA`), backlog rules, and branches only in eligibility context (ignoring venues like `CSE Seminar Hall`).

### 23. How are actions extracted?
`src/action_extractor.py` segments sentences, filters out past/completed/cancelled/exempt statements (`was conducted`, `need not apply`), finds student-directed or imperative action verbs via spaCy POS + dependency parsing, splits coordinated clauses (`Bring ... and submit ...`), and tags obligation strength (`required`, `recommended`, `requested`, `instruction`).

### 24. How are negative instructions handled?
Negated instructions containing markers such as `do not`, `must not`, `never`, `strictly prohibited`, or `not allowed` are classified with `requirement_level="prohibited"` and `action_type="prohibition"` and displayed separately from positive checklist items.

### 25. What is a confusion matrix?
A confusion matrix is a $C \times C$ grid where rows represent true categories and columns represent predicted categories. Diagonal cells show correct predictions, while off-diagonal cells reveal category confusions (for example, `10` *General Announcement* test notices misclassified as *Placement* by calibrated `Linear SVM`).

### 26. What is accuracy?
Accuracy is the fraction of total predictions that match the true label: $\text{Correct Predictions} / \text{Total Samples}$.

### 27. What is precision?
Precision measures exactness—out of all predicted positives, how many are truly positive: $TP / (TP + FP)$.

### 28. What is recall?
Recall measures completeness—out of all actual ground-truth positives, how many were successfully recovered: $TP / (TP + FN)$.

### 29. What is F1-score?
F1-score is the harmonic mean of precision and recall: $2 \cdot P \cdot R / (P + R)$, penalizing extreme imbalance between precision and recall.

### 30. What is macro F1-score?
Macro F1 computes F1 independently for each of the six categories and takes their unweighted average. It prevents strong performance on easy categories (`Assignment = 1.0000`, `Workshop = 1.0000`) from hiding weaker performance on harder categories (`General Announcement = 0.5000`).

### 31. What is data leakage?
Data leakage occurs when information from validation or test partitions influences feature construction or training—for example, fitting TF-IDF on the entire dataset or placing notices from the same phrasing template in both train and test splits.

### 32. How is the dataset divided?
The 600 synthetic notices span 120 unique `template_group` tags (20 per category). Each category is split by group into `14` training groups (**420** notices, 70%), `3` validation groups (**90** notices, 15%), and `3` test groups (**90** notices, 15%), ensuring zero template-group overlap.

### 33. Why is a synthetic dataset used?
Collecting, cleaning, and annotating 600+ real institutional notices requires multi-semester institutional permission and privacy sanitization. A reproducible synthetic corpus (`seed=42`) enables controlled, balanced, privacy-safe academic benchmarking.

### 34. What are the limitations of synthetic data?
Synthetic templates lack real-world noise such as typos, broken PDF line wraps, Hinglish/Kannada code-mixing, WhatsApp slang, and tabular circulars; therefore synthetic accuracy (`83.33%`–`85.56%`) does not directly guarantee equivalent accuracy on uncurated real college notices.

### 35. Why is Streamlit used?
Streamlit enables building a clean, responsive multi-page Python web interface (`app.py`, `pages/`) directly over `NoticeAnalyzer` with `@st.cache_resource` model caching and native download buttons, avoiding separate React/JavaScript backend complexity.

### 36. What is the system architecture?
NoticeLens follows a dual-representation pipeline: `app.py` validates input and calls `NoticeAnalyzer` (`src/pipeline.py`). One branch runs text preprocessing + TF-IDF + ML classification; the parallel branch runs spaCy NER, deadline/event extraction, eligibility extraction, POS/dependency action extraction, and offline link extraction on the original text, merging results into JSON, CSV, and ReportLab PDF outputs.

### 37. How is the application tested?
Through **95 automated Pytest tests** (`tests/`): unit tests across all NLP modules (`test_preprocessing.py`, `test_classifier.py`, `test_entity_extractor.py`, `test_deadline_extractor.py`, `test_eligibility_extractor.py`, `test_action_extractor.py`, `test_pipeline.py`), ReportLab PDF verification (`test_report_generator.py`), 20 integration scenarios (`test_integration.py`), and Streamlit `AppTest` UI tests (`test_app.py`), plus `scripts/verify_project.py`.

### 38. What is the time required to analyze a notice?
After one-time model loading (`1138.03 ms`) and warm-up (`6831.35 ms`), benchmarked across 36 warmed-up notices on CPU (`AMD64`, 12 cores), per-notice latency averages **142.97 ms** (median **131.73 ms**, 95th percentile **247.17 ms**; ~80 ms for short notices and ~222 ms for long notices).

### 39. What are the limitations?
English-only support, synthetic training data, Platt calibration skew on small training subsets for `General Announcement`, occasional statistical NER false positives on capitalized course titles, and rule limitations on postponed double-date sentences or implicit reporting times.

### 40. What improvements can be made in the future?
Collecting curated real college notices, adding OCR for scanned PDFs/images, multilingual notice support, `.ics` calendar export, email/portal ingestion, and lightweight fine-tuned transformer classifiers.
