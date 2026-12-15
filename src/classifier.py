"""TF-IDF feature extraction and traditional ML notice classification."""

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CATEGORIES,
    DEFAULT_TIMEZONE,
    FILE_ENCODING,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    PROCESSED_DATASET_PATH,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    SPLIT_RATIOS,
    TFIDF_PARAMS,
)
from src.preprocessing import preprocess_text
from src.utils import ensure_directory, validate_notice_text, write_json


def create_stratified_group_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train (~70%), val (~15%), test (~15%) with group isolation.

    Notices sharing the same ``template_group`` never cross partition boundaries,
    while category proportions remain balanced across all three splits.
    """
    required_cols = {"notice_id", "notice_text", "category", "template_group"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for category in CATEGORIES:
        cat_df = df[df["category"] == category]
        if cat_df.empty:
            continue

        groups = sorted(cat_df["template_group"].unique().tolist())
        shuffled_indices = rng.permutation(len(groups))
        shuffled_groups = [groups[i] for i in shuffled_indices]

        n_groups = len(shuffled_groups)
        if n_groups < 3:
            raise ValueError(
                f"Category '{category}' has only {n_groups} template groups; "
                "need at least 3 groups for train/val/test separation."
            )

        n_val = max(1, round(n_groups * SPLIT_RATIOS["val"]))
        n_test = max(1, round(n_groups * SPLIT_RATIOS["test"]))
        if n_val + n_test >= n_groups:
            n_val = 1
            n_test = 1
        n_train = n_groups - n_val - n_test

        train_groups = set(shuffled_groups[:n_train])
        val_groups = set(shuffled_groups[n_train : n_train + n_val])
        test_groups = set(shuffled_groups[n_train + n_val :])

        train_parts.append(cat_df[cat_df["template_group"].isin(train_groups)])
        val_parts.append(cat_df[cat_df["template_group"].isin(val_groups)])
        test_parts.append(cat_df[cat_df["template_group"].isin(test_groups)])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    # Shuffle rows deterministically within each split
    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = val_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = test_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return train_df, val_df, test_df


def build_candidate_pipelines(seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Create the three Scikit-learn TF-IDF + classifier pipelines."""
    def make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=int(TFIDF_PARAMS["max_features"]),
            ngram_range=tuple(TFIDF_PARAMS["ngram_range"]),  # type: ignore[arg-type]
            min_df=int(TFIDF_PARAMS["min_df"]),
            sublinear_tf=bool(TFIDF_PARAMS["sublinear_tf"]),
        )

    return {
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                ("clf", MultinomialNB()),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                ("clf", LinearSVC(random_state=seed, dual="auto")),
            ]
        ),
    }


def _compute_summary_metrics(y_true: pd.Series | list[str], y_pred: np.ndarray) -> dict[str, float]:
    """Compute rounded accuracy, macro precision, macro recall, macro F1, weighted F1."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
    }


def prepare_processed_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    processed_path: Path = PROCESSED_DATASET_PATH,
) -> pd.DataFrame:
    """Load raw notices, generate preprocessed text column, and save processed CSV."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. "
            "Run: python -m scripts.generate_dataset"
        )
    df = pd.read_csv(raw_path, encoding=FILE_ENCODING)
    if df.empty:
        raise ValueError(f"Raw dataset at {raw_path} is empty.")

    df["processed_text"] = df["notice_text"].astype(str).apply(preprocess_text)
    ensure_directory(processed_path.parent)
    df.to_csv(processed_path, index=False, encoding=FILE_ENCODING)
    return df


def train_models(
    raw_path: Path = RAW_DATASET_PATH,
    processed_path: Path = PROCESSED_DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train all three classifiers, select best via validation macro F1, and persist artifact."""
    df = prepare_processed_dataset(raw_path=raw_path, processed_path=processed_path)
    train_df, val_df, test_df = create_stratified_group_splits(df, seed=seed)

    # Verify strict template group isolation across splits
    train_groups = set(train_df["template_group"])
    val_groups = set(val_df["template_group"])
    test_groups = set(test_df["template_group"])
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise AssertionError("Data leakage detected: template groups overlap across partitions.")

    X_train = train_df["processed_text"]
    y_train = train_df["category"]
    X_val = val_df["processed_text"]
    y_val = val_df["category"]

    pipelines = build_candidate_pipelines(seed=seed)
    validation_results: dict[str, dict[str, float]] = {}

    for algo_name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val)
        validation_results[algo_name] = _compute_summary_metrics(y_val, val_preds)

    # Select best algorithm strictly on validation macro F1 (tie-breaker: Logistic Regression)
    preference_order = {
        "Logistic Regression": 3,
        "Linear SVM": 2,
        "Multinomial Naive Bayes": 1,
    }
    selected_algorithm = max(
        validation_results.keys(),
        key=lambda name: (
            validation_results[name]["macro_f1"],
            validation_results[name]["accuracy"],
            preference_order.get(name, 0),
        ),
    )

    if selected_algorithm == "Linear SVM":
        # Calibrate LinearSVC using training data only so probability estimates are available
        calibrated_pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=int(TFIDF_PARAMS["max_features"]),
                        ngram_range=tuple(TFIDF_PARAMS["ngram_range"]),  # type: ignore[arg-type]
                        min_df=int(TFIDF_PARAMS["min_df"]),
                        sublinear_tf=bool(TFIDF_PARAMS["sublinear_tf"]),
                    ),
                ),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(random_state=seed, dual="auto"),
                        cv=5,
                        method="sigmoid",
                    ),
                ),
            ]
        )
        calibrated_pipeline.fit(X_train, y_train)
        selected_pipeline = calibrated_pipeline
    else:
        selected_pipeline = pipelines[selected_algorithm]

    ensure_directory(model_path.parent)
    joblib.dump(selected_pipeline, model_path)
    load_model.cache_clear()

    timestamp = datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).isoformat(timespec="seconds")
    metadata: dict[str, Any] = {
        "selected_algorithm": selected_algorithm,
        "selection_criterion": "validation_macro_f1",
        "training_dataset_size": int(len(train_df)),
        "validation_dataset_size": int(len(val_df)),
        "testing_dataset_size": int(len(test_df)),
        "category_names": list(CATEGORIES),
        "random_seed": seed,
        "validation_metrics": validation_results,
        "selected_validation_metrics": validation_results[selected_algorithm],
        "tfidf_params": {
            "max_features": TFIDF_PARAMS["max_features"],
            "ngram_range": list(TFIDF_PARAMS["ngram_range"]),  # type: ignore[arg-type]
            "min_df": TFIDF_PARAMS["min_df"],
            "sublinear_tf": TFIDF_PARAMS["sublinear_tf"],
        },
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "model_version": MODEL_VERSION,
        "training_timestamp": timestamp,
    }
    write_json(metadata, metadata_path)

    return {
        "metadata": metadata,
        "pipelines": pipelines,
        "selected_pipeline": selected_pipeline,
        "splits": {
            "train": train_df,
            "val": val_df,
            "test": test_df,
        },
    }


@lru_cache(maxsize=2)
def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load and cache the saved Scikit-learn classification pipeline."""
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Trained classifier model not found at {resolved}. "
            "Run: python -m scripts.train_model"
        )
    return joblib.load(resolved)


def predict_category(
    text: str,
    model: Pipeline | None = None,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    preprocessed_text: str | None = None,
) -> dict[str, Any]:
    """Predict the category and calibrated confidence score for a notice."""
    validate_notice_text(text)
    pipeline = model if model is not None else load_model()
    processed = (
        preprocessed_text if preprocessed_text is not None else preprocess_text(text)
    )

    if not processed.strip():
        predicted = str(pipeline.predict([""])[0])
        probs = pipeline.predict_proba([""])[0]
        confidence = round(float(np.max(probs)), 4)
        return {
            "category": predicted,
            "confidence": confidence,
            "warning": (
                "Notice contains no informative English tokens after preprocessing; "
                f"classification confidence ({confidence:.2f}) should be treated cautiously."
            ),
        }

    probs = pipeline.predict_proba([processed])[0]
    classes = list(pipeline.classes_)
    best_idx = int(np.argmax(probs))
    predicted_category = str(classes[best_idx])
    confidence = round(float(probs[best_idx]), 4)

    warning: str | None = None
    if confidence < confidence_threshold:
        warning = (
            f"Low classification confidence ({confidence:.2f} < {confidence_threshold:.2f}); "
            "manual review of the predicted category is recommended."
        )

    return {
        "category": predicted_category,
        "confidence": confidence,
        "warning": warning,
    }
