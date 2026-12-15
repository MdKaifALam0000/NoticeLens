# NoticeLens NLP & Machine Learning Algorithms Guide

This document explains every Natural Language Processing and Machine Learning technique used in **NoticeLens** in clear, practical terms suitable for academic review and viva demonstration.

---

## 1. Text Preprocessing Pipeline

NoticeLens separates text representation by task:
- **Processed text** (lowercased, punctuation-cleaned, stopword-filtered, lemmatized) is used for **classification** so the TF-IDF vocabulary focuses on meaningful root words.
- **Original text** is preserved for **entity, deadline, eligibility, action, and link extraction** because capitalization, punctuation, decimals (`7.5`), URLs, and date symbols (`18/12/2026`) carry crucial structural clues.

### 1.1 Normalization
Text normalization standardizes Unicode characters, expands common contractions (`don't` -> `do not`), removes noisy URLs/emails from classification features, converts text to lowercase, trims extra whitespace, and strips unnecessary punctuation while preserving decimal points between digits (`7.5`).

### 1.2 Tokenization
Tokenization splits a sentence into smaller units called **tokens** (words and numbers). NoticeLens uses deterministic pattern-based word tokenization (`RegexpTokenizer`) so numeric tokens like `7.5` and `2027` stay intact without requiring extra external tokenizer downloads.

### 1.3 Stop-Word Removal (with Negation Preservation)
Stop-words are very frequent words (`the`, `is`, `in`, `for`, `of`) that carry little topic signal on their own. Removing them shrinks the vocabulary and reduces noise.  
However, **negation words (`not`, `no`, `never`, `without`, `nor`, `neither`) are explicitly preserved**, because phrases like *"no active backlogs"* or *"do not bring"* reverse the meaning of a sentence.

### 1.4 Lemmatization
Lemmatization converts inflected words to their dictionary base form (**lemma**) using NLTK's `WordNetLemmatizer`:
- `notices` -> `notice`
- `students` -> `student`
- `submitted` -> `submit`

Unlike stemming (which blindly chops off word endings and can create non-words like `studi`), lemmatization produces valid English words and reduces feature sparsity.

---

## 2. Feature Representation Using TF-IDF

Machine learning classifiers cannot read raw strings directly; text must be converted into numerical vectors.

### 2.1 Bag of Words (BoW)
Bag of Words represents each document by counting how often each vocabulary word occurs, ignoring grammar and word order.

### 2.2 Term Frequency (TF)
Term Frequency measures how often a term $t$ appears in a single document $d$. NoticeLens uses **sublinear TF scaling** (`sublinear_tf=True`), which replaces raw count $f_{t,d}$ with $1 + \log(f_{t,d})$ when $f_{t,d} > 0$, preventing repeated words from dominating the score.

### 2.3 Inverse Document Frequency (IDF)
Inverse Document Frequency down-weights words that appear across almost every notice (e.g., `students`, `college`) and boosts words distinctive to specific categories (e.g., `cgpa`, `hall ticket`, `scholarship`):
$$\text{IDF}(t) = \log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
where $N$ is the number of training notices and $\text{df}(t)$ is the number of notices containing term $t$.

### 2.4 TF-IDF
$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$
A term gets a high TF-IDF weight when it appears frequently in a specific notice and rarely across all other notices.

### 2.5 Unigrams and Bigrams
With `ngram_range=(1, 2)`:
- **Unigrams** are single tokens (`assignment`, `scholarship`, `placement`).
- **Bigrams** are adjacent two-word pairs (`hall ticket`, `active backlogs`, `placement drive`, `seminar hall`).

Bigrams preserve helpful local phrases that single words lose.

### 2.6 Sparse Feature Vectors
Out of a 5,000-feature vocabulary (`max_features=5000`), a single short notice typically contains only 15 to 40 active n-grams. Storing only non-zero entries in a **sparse matrix** keeps memory usage minimal and inference fast on a regular CPU laptop.

> **Leakage Prevention:** The `TfidfVectorizer` is fitted **only on the training partition** inside a Scikit-learn `Pipeline`. Validation and test notices are transformed using the already-fitted vocabulary and IDF weights.

---

## 3. Notice Classification Algorithms

NoticeLens compares three classical linear/probabilistic supervised learning models on identical dataset splits:

### 3.1 Multinomial Naive Bayes (Baseline)
- **Idea:** Applies Bayes' theorem assuming features (n-grams) are conditionally independent given the category.
- **Why included:** Very fast, interpretable probabilistic baseline for bag-of-words/TF-IDF text classification.

### 3.2 Logistic Regression (Primary Proposed Classifier)
- **Idea:** Learns a linear weight vector $w_c$ for each notice category $c$ and maps linear scores to calibrated probabilities via the softmax (multinomial) function.
- **Why proposed:** Handles correlated n-grams much better than Naive Bayes, directly outputs calibrated class probabilities (`predict_proba`) for confidence thresholding, and offers interpretable feature weights.

### 3.3 Linear Support Vector Machine (`LinearSVC`)
- **Idea:** Finds maximum-margin separating hyperplanes between notice categories in high-dimensional TF-IDF space.
- **Calibration note:** Standard `LinearSVC` outputs signed margin distances rather than probabilities. If selected via validation macro F1, NoticeLens wraps `LinearSVC` with `CalibratedClassifierCV(..., cv=5, method="sigmoid")` (Platt scaling) fitted **only on training data** so probability estimates remain well-calibrated.

---

## 4. Rule-Based + Linguistic Information Extraction

### 4.1 Named Entity Recognition (NER)
NoticeLens uses spaCy's `en_core_web_sm` statistical NER pipeline to identify `ORG`, `PERSON`, `DATE`, `TIME`, `GPE`, `LOC`, `FAC`, and `MONEY`. Because general-domain NER models trained on news text can miss campus-specific venues (such as `Seminar Hall 2`, `Room No. 304`, `CSE Computer Lab 3`, `Placement Cell`), NoticeLens augments spaCy with domain regex patterns and filters false-positive `ORG` tags on academic codes like `CGPA` or `CSE`.

### 4.2 Part-of-Speech (POS) Tagging
POS tagging assigns grammatical categories (`VERB`, `NOUN`, `AUX`, `ADJ`) to every token. NoticeLens uses POS tags in `src/action_extractor.py` to locate imperative and modal action verbs (`register`, `submit`, `bring`, `upload`) while ignoring non-action noun phrases.

### 4.3 Dependency Parsing
Dependency parsing constructs a grammatical tree linking verbs to their subjects (`nsubj`, `nsubjpass`), auxiliaries (`must`, `should`), negations (`not`, `never`), and coordinated clauses (`conj`). This enables NoticeLens to:
- Split multiple actions inside one sentence (*"Bring your college ID card and submit your updated resume"*).
- Reject descriptive company statements (*"Infosys will conduct..."*) where the subject is an organization rather than students.
- Flag negative rules (*"Do not bring electronic devices"*) as `prohibited`.

### 4.4 Regular Expressions & `dateparser`
Regular expressions extract structured patterns reliably offline:
- URLs and email addresses (trimming trailing sentence punctuation)
- CGPA (`0–10` validated), percentage (`0–100` validated), graduation batches, branches, semesters, degrees, and backlog rules
- Temporal candidates (`18/12/2026`, `2026-12-18`, `18 December 2026`, `tomorrow`, `next Monday`), which are resolved using `dateparser` with Indian `DMY` date order and `Asia/Kolkata` timezone against an explicit `reference_date`.

Contextual keyword windows separate **deadlines** (*before, by, last date, deadline, closes on*) from **events** (*conducted on, scheduled on, held on, starts on*).

---

## 5. Evaluation Metrics

Let $TP$, $FP$, and $FN$ denote True Positives, False Positives, and False Negatives:

- **Accuracy:** Fraction of all predictions that are correct:
  $$\text{Accuracy} = \frac{\text{Correct Predictions}}{\text{Total Samples}}$$
- **Precision:** Out of all predicted items/labels, how many were actually right:
  $$\text{Precision} = \frac{TP}{TP + FP}$$
- **Recall:** Out of all true items/labels that exist, how many were successfully found:
  $$\text{Recall} = \frac{TP}{TP + FN}$$
- **F1-score:** Harmonic mean balancing Precision and Recall:
  $$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Macro F1-score:** Unweighted average of per-class F1 scores across all six categories. NoticeLens uses **validation macro F1** for model selection so every category has equal importance.
- **Weighted F1-score:** Average weighted by per-class support.
