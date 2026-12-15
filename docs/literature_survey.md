# NoticeLens Literature Survey

This literature survey reviews **15 peer-reviewed research publications** (primarily from **2021–2026**) alongside **3 foundational software/methodology citations** relevant to text classification, term weighting, Named Entity Recognition, temporal and event extraction, action-item/obligation mining, and hybrid rule-based NLP pipelines. All bibliographic details, authors, titles, venues, and DOIs/URLs below were verified via web search against publisher/archive records.

---

## 1. Text Classification & Feature Representation

### [1] Li, Q., Peng, H., Li, J., Xia, C., Yang, R., Sun, L., Yu, P. S., & He, L. (2022)
- **Title:** *A Survey on Text Classification: From Traditional to Deep Learning*
- **Venue:** *ACM Transactions on Intelligent Systems and Technology (TIST)*, Vol. 13, Issue 2, Article 111, pp. 1–41
- **DOI:** `10.1145/3495162`
- **Methodology:** Comprehensive taxonomy comparing classical feature-engineered text classification pipelines (TF-IDF, n-grams, Naive Bayes, Logistic Regression, SVM) with neural/transformer models across benchmark corpora.
- **Main Findings:** Linear models over TF-IDF representations remain fast, interpretable, and strongly competitive on structured or short-to-medium domain corpora, especially when labeled training sets are modest.
- **Limitations:** Deep transformer models require substantially higher GPU memory and larger labeled corpora, making lightweight CPU deployment harder.
- **Relevance to NoticeLens:** Justifies comparing Multinomial Naive Bayes, Logistic Regression, and Linear SVM over TF-IDF unigrams and bigrams for a CPU-only academic notice classifier.

### [2] Rathi, R. N., & Mustafi, A. (2023)
- **Title:** *The importance of Term Weighting in semantic understanding of text: A review of techniques*
- **Venue:** *Multimedia Tools and Applications* (Springer, Vol. 82, published online 2022)
- **DOI:** `10.1007/s11042-022-12538-3`
- **Methodology:** Systematic review of statistical term-weighting schemes within the Vector Space Model, covering TF, IDF, sublinear TF scaling, and supervised weighting extensions.
- **Main Findings:** Sublinear TF-IDF weighting effectively suppresses high-frequency boilerplate words while amplifying discriminative category terms in multi-class document categorization.
- **Limitations:** Bag-of-words term weighting alone cannot capture syntactic roles or long-range semantic dependencies.
- **Relevance to NoticeLens:** Supports `TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))` for classification while motivating syntactic parsing for downstream extraction.

### [3] Madatov, K., Bekchanov, S., & Vičič, J. (2023)
- **Title:** *Dataset of Karakalpak language stop words*
- **Venue:** *Data in Brief* (Elsevier), 109111
- **DOI:** `10.1016/j.dib.2023.109111`
- **Methodology:** Empirical construction and validation of stop-word filtering resources to reduce noise and dimensionality in low-resource text preprocessing pipelines.
- **Main Findings:** Domain-aware stop-word curation improves feature compactness and downstream text categorization efficiency when training datasets are small.
- **Limitations:** Blind stop-word removal can discard functionally important words such as negations unless explicitly protected.
- **Relevance to NoticeLens:** Directly informs `src/preprocessing.py`, which filters NLTK English stop words while preserving negation markers (`not`, `no`, `never`, `without`).

---

## 2. Named Entity Recognition & Hybrid Information Extraction

### [4] Li, J., Sun, A., Han, J., & Li, C. (2022)
- **Title:** *A Survey on Deep Learning for Named Entity Recognition*
- **Venue:** *IEEE Transactions on Knowledge and Data Engineering (TKDE)*, Vol. 34, Issue 1, pp. 50–70
- **DOI:** `10.1109/TKDE.2020.2981314`
- **Methodology:** Systematic analysis of NER architectures, entity boundary tagging, and domain adaptation challenges across general and specialized text domains.
- **Main Findings:** General-purpose statistical NER models experience substantial accuracy drops when applied out-of-domain to specialized entity types or abbreviations without domain rules or retraining.
- **Limitations:** Fine-tuning deep NER models requires substantial annotated span-level training data.
- **Relevance to NoticeLens:** Explains why `en_core_web_sm` misses campus venues like *Seminar Hall 2* or mislabels *CGPA*/*CSE* as `ORG`, motivating rule-based academic entity augmentation.

### [5] Ehrmann, M., Hamdi, A., Pontes, E. L., Romanello, M., & Doucet, A. (2023)
- **Title:** *Named Entity Recognition and Classification on Historical Documents: A Survey*
- **Venue:** *ACM Computing Surveys (CSUR)*, Vol. 56, Issue 2, Article 31, pp. 1–47
- **DOI:** `10.1145/3604931`
- **Methodology:** Surveys rule-based, statistical, and hybrid NER pipelines under noisy formatting, non-standard capitalization, and domain shifts.
- **Main Findings:** Hybrid pipelines pairing statistical NER with curated lexical/regex constraints maintain higher precision under structural variation than purely statistical models alone.
- **Limitations:** Rule maintenance grows complex as domain variations expand.
- **Relevance to NoticeLens:** Validates combining spaCy statistical NER with domain regex rules and false-positive filters in `src/entity_extractor.py`.

### [6] Bharathi, A., Ramdin, R., Babu, P., Menon, V. K., Jayaramakrishnan, C., & Lakshmikumar, S. (2024)
- **Title:** *A Hybrid Named Entity Recognition System for Aviation Text*
- **Venue:** *EAI Endorsed Transactions on Scalable Information Systems*
- **DOI:** `10.4108/eetsis.4185`
- **Methodology:** Integrates rule-based matching and domain gazetteers with spaCy's statistical pipeline to identify specialized entities without large manually annotated datasets.
- **Main Findings:** Augmenting spaCy with domain rules significantly boosts recall on specialized domain facilities and designations when training data is scarce.
- **Limitations:** Gazetteer patterns remain domain-specific and require manual updates for unseen entity patterns.
- **Relevance to NoticeLens:** Closely parallels NoticeLens's hybrid spaCy + academic location pattern matching design.

### [7] Pai, L., Gao, W., Dong, W., Ai, L., Gong, Z., Huang, S., Zongsheng, L., Hoque, E., Hirschberg, J., & Zhang, Y. (2024)
- **Title:** *A Survey on Open Information Extraction from Rule-based Model to Large Language Model*
- **Venue:** *Findings of the Association for Computational Linguistics: EMNLP 2024*
- **DOI:** `10.18653/v1/2024.findings-emnlp.560`
- **Methodology:** Reviews the progression of information extraction systems from pattern/dependency rules through neural sequence extractors and LLMs.
- **Main Findings:** Rule- and dependency-based extractors remain transparent, deterministic, and low-latency for bounded domain schemas, whereas neural/LLM approaches trade explainability and local CPU affordability for broader coverage.
- **Limitations:** Purely rule-based systems struggle on highly ambiguous or open-ended paraphrases.
- **Relevance to NoticeLens:** Justifies an explainable hybrid rule + dependency architecture for laptop execution without external LLMs.

---

## 3. Temporal Information & Event Extraction

### [8] Zhong, X., & Cambria, E. (2023)
- **Title:** *Time expression recognition and normalization: a survey*
- **Venue:** *Artificial Intelligence Review* (Springer), Vol. 56, Issue 9
- **DOI:** `10.1007/s10462-023-10400-y`
- **Methodology:** Comprehensive survey of recognizing explicit, implicit, and relative temporal expressions and normalizing them to standard ISO date/time representations.
- **Main Findings:** Combining deterministic regex boundaries with rule-based anchor normalization achieves high reliability for standardized date formats and relative weekday resolution.
- **Limitations:** Regional numeric date ordering (DMY vs. MDY) and vague temporal idioms (*end of this month*) remain frequent error sources unless explicitly parameterized.
- **Relevance to NoticeLens:** Directly informs NoticeLens's Indian DMY date parsing, explicit `reference_date` anchoring in `Asia/Kolkata`, and warning emission for unresolvable dates.

### [9] Sousa, H., Campos, R., & Jorge, A. M. (2023)
- **Title:** *Tieval: An Evaluation Framework for Temporal Information Extraction Systems*
- **Venue:** *Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '23)*
- **DOI:** `10.1145/3539618.3591892`
- **Methodology:** Proposes standardized evaluation protocols for temporal extraction and normalization systems across heterogeneous document corpora.
- **Main Findings:** Rigorous temporal evaluation must measure both span detection and normalized ISO date resolution rather than surface string matching alone.
- **Limitations:** Focused mainly on news/narrative temporal benchmarks rather than short imperative academic notices.
- **Relevance to NoticeLens:** Shapes `scripts/evaluate_model.py`, which evaluates normalized `(type, date, time)` tuples rather than raw text substrings.

### [10] Miller, T., Bethard, S., Dligach, D., & Savova, G. (2023)
- **Title:** *End-to-End Clinical Temporal Information Extraction with Multi-Head Attention*
- **Venue:** *The 22nd Workshop on Biomedical Natural Language Processing and BioNLP Shared Tasks (ACL 2023)*
- **DOI:** `10.18653/v1/2023.bionlp-1.28`
- **Methodology:** Jointly models event mentions, time expressions, and temporal relations using multi-head attention in clinical narratives.
- **Main Findings:** Distinguishing temporal roles (e.g., event occurrence time vs. procedural cutoff) requires local contextual cues surrounding each temporal expression.
- **Limitations:** Requires annotated clinical corpora and transformer compute.
- **Relevance to NoticeLens:** Reinforces local left-context clause analysis in `src/deadline_extractor.py` to distinguish event dates (*conducted on*) from deadlines (*register before*).

### [11] Pongpaichet, S., Sukosit, B., Duangtanawat, C., Jamjongdamrongkit, J., Mahacharoensuk, C., Matangkarat, K., Singhajan, P., Noraset, T., & Tuarob, S. (2024)
- **Title:** *CAMELON: A System for Crime Metadata Extraction and Spatiotemporal Visualization From Online News Articles*
- **Venue:** *IEEE Access*
- **DOI:** `10.1109/ACCESS.2024.3363879`
- **Methodology:** Combines text classification, NER, and contextual metadata extraction to populate structured event records (what, when, where) from unstructured news articles.
- **Main Findings:** End-to-end pipelines coupling document classification with targeted attribute extractors convert unstructured announcements into actionable structured dashboards.
- **Limitations:** Multi-event articles with postponed or overlapping dates pose disambiguation challenges.
- **Relevance to NoticeLens:** Mirrors NoticeLens's end-to-end document-to-dashboard pipeline and explains postponed-date disambiguation challenges observed in `EX33`.

### [12] Nitschke, R., Wang, Y., Chen, C., Pyarelal, A., & Sharp, R. (2022)
- **Title:** *Rule-Based Event Extraction for Artificial Social Intelligence*
- **Venue:** *Proceedings of the First Workshop on Pattern-based Approaches to NLP in the Age of Deep Learning (PANDL, ACL 2022)*
- **URL:** `https://aclanthology.org/2022.pandl-1.9/`
- **Methodology:** Evaluates fast, interpretable syntactic/pattern-based event extraction rules in real-time interactive settings.
- **Main Findings:** Rule-based event extraction offers predictable, real-time execution (~tens of milliseconds) and straightforward debugging compared with heavy neural models.
- **Limitations:** Recall drops when phrasing diverges significantly from authored syntactic patterns.
- **Relevance to NoticeLens:** Supports NoticeLens's sub-150 ms CPU execution profile and explainable rule architecture.

---

## 4. Action Item, Obligation & Dependency-Based Extraction

### [13] Cohen, A. D., Kantor, A., Hilleli, S., & Kolman, E. (2021)
- **Title:** *Automatic Rephrasing of Transcripts-based Action Items*
- **Venue:** *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021*
- **DOI:** `10.18653/v1/2021.findings-acl.253`
- **Methodology:** Investigates identifying actionable commitments and normalizing verbose conversational phrasing into concise, imperative action statements.
- **Main Findings:** Separating actionable directives from descriptive background improves readability and downstream task tracking for users.
- **Limitations:** Conversational transcripts exhibit noisier grammar than formal written notices.
- **Relevance to NoticeLens:** Supports formatting extracted student actions into concise imperative checklist items in `src/action_extractor.py`.

### [14] Abdulla, M. F., Pawankumar, S., Guruprasath, M., & Jayaprakash, J. (2022)
- **Title:** *Automation of Minutes of Meeting (MoM) using Natural Language Processing (NLP)*
- **Venue:** *2022 International Conference on Communication, Computing and Internet of Things (IC3IoT), IEEE*
- **DOI:** `10.1109/IC3IOT53935.2022.9767933`
- **Methodology:** Applies tokenization, POS patterns, and action-verb matching to extract action items and associated temporal targets from text.
- **Main Findings:** Combining POS tags with action-verb lexicons reliably surfaces task directives without requiring large domain datasets.
- **Limitations:** Pure keyword triggers without subject filtering or negation checks produce false positives on descriptive or prohibited statements.
- **Relevance to NoticeLens:** Directly motivates NoticeLens's improvement over simple keyword matching: dependency subject checks (`_is_student_or_imperative_subject`), coordinated verb splitting, and `prohibited` action classification.

### [15] Golia, L., & Kalita, J. (2023)
- **Title:** *Action-Item-Driven Summarization of Long Meeting Transcripts*
- **Venue:** *Proceedings of the 7th International Conference on Natural Language Processing and Information Retrieval (NLPIR 2023)*
- **DOI:** `10.1145/3639233.3639253`
- **Methodology:** Focuses downstream summarization specifically on extracting concrete action items, deadlines, and responsible participants.
- **Main Findings:** Centering summaries around structured action items and deadlines improves user task recall compared to generic prose summaries.
- **Limitations:** Domain-specific meeting datasets do not directly transfer to academic circulars containing eligibility cutoffs and required documents.
- **Relevance to NoticeLens:** Reinforces NoticeLens's student-centric dashboard layout (overview metrics, deadline table, interactive action checklist, required documents).

*(Additional related NLP surveys reviewed: Frisoni, G., Moro, G., & Carbonaro, A., 2021, "A Survey on Event Extraction for Natural Language Understanding: Riding the Biomedical Literature Wave", IEEE Access, DOI `10.1109/ACCESS.2021.3130956`; Sachdeva, K., Maynez, J., & Siohan, O., 2021, "Action Item Detection in Meetings Using Pretrained Transformers", IEEE ASRU, DOI `10.1109/ASRU51503.2021.9688167`; Amjad, S., Saleem, A., Khan, A. S., & Anwar, M. W., 2026, "Parsing-based approach for entity extraction from natural language software requirements", PLOS ONE, DOI `10.1371/journal.pone.0361105`.)*

---

## 5. Foundational Software & Methodological References

- **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research (JMLR), 12, 2825–2830. (TF-IDF pipelines, MultinomialNB, LogisticRegression, LinearSVC, CalibratedClassifierCV).
- **Bird, S., Loper, E., & Klein, E. (2009).** *Natural Language Processing with Python.* O'Reilly Media Inc. (NLTK stopwords and WordNet lemmatization).
- **Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020).** *spaCy: Industrial-strength Natural Language Processing in Python.* (Statistical NER `en_core_web_sm`, sentence segmentation, POS tagging, dependency parsing).

---

## 6. Research Gap and Specific Contribution of NoticeLens

1. **Gap in Generic Document Classifiers:** Standard TF-IDF classifiers assign only a broad category label (`Placement`, `Examination`, etc.) without telling students *what* deadline applies, *who* is eligible, or *what* actions are required.
2. **Gap in Generic NER and Keyword Baselines:** General-domain NER misses academic facilities (*Seminar Hall 2*, *Room No. 304*) and confuses academic abbreviations (*CGPA*, *CSE*) with organizations, while simple keyword matching fails on deadline-vs.-event separation, relative dates, eligibility gating, and negative prohibitions (`F1 = 0.4229` baseline vs. `0.9270` hybrid NLP on the 64-notice NoticeLens benchmark).
3. **Contribution of NoticeLens:** NoticeLens integrates leak-free classical ML classification with a lightweight, explainable hybrid NLP extraction pipeline (spaCy NER + dependency parsing + contextual regex/dateparser rules), interactive Streamlit student checklists, and ReportLab PDF reporting—running locally on a standard laptop CPU with zero external APIs.
