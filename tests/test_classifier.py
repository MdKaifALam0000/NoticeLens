"""Unit and integration tests for src.classifier."""

import pandas as pd
import pytest

from src.classifier import (
    create_stratified_group_splits,
    load_model,
    predict_category,
)
from src.config import (
    CATEGORIES,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RAW_DATASET_PATH,
)
from src.utils import read_json


def test_dataset_is_balanced_and_has_600_plus_notices() -> None:
    assert RAW_DATASET_PATH.exists(), "Raw dataset CSV must exist"
    df = pd.read_csv(RAW_DATASET_PATH)
    assert len(df) >= 600
    assert list(df.columns) == [
        "notice_id",
        "notice_text",
        "category",
        "template_group",
        "source_type",
    ]
    assert df["notice_text"].nunique() == len(df)
    counts = df["category"].value_counts().to_dict()
    for category in CATEGORIES:
        assert counts.get(category, 0) == 100


def test_splits_prevent_template_group_data_leakage() -> None:
    df = pd.read_csv(RAW_DATASET_PATH)
    train_df, val_df, test_df = create_stratified_group_splits(df)

    train_groups = set(train_df["template_group"])
    val_groups = set(val_df["template_group"])
    test_groups = set(test_df["template_group"])

    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    # Verify category balance across partitions
    for split_df in (train_df, val_df, test_df):
        assert set(split_df["category"].unique()) == set(CATEGORIES)


def test_model_and_metadata_exist_with_required_fields() -> None:
    assert MODEL_PATH.exists(), "Trained model file must exist"
    assert MODEL_METADATA_PATH.exists(), "Model metadata JSON must exist"

    metadata = read_json(MODEL_METADATA_PATH)
    required_keys = {
        "selected_algorithm",
        "training_dataset_size",
        "validation_dataset_size",
        "testing_dataset_size",
        "category_names",
        "random_seed",
        "validation_metrics",
        "model_version",
        "training_timestamp",
    }
    assert required_keys.issubset(metadata.keys())
    assert metadata["selected_algorithm"] in {
        "Multinomial Naive Bayes",
        "Logistic Regression",
        "Linear SVM",
    }


def test_load_model_returns_working_pipeline() -> None:
    model = load_model()
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


@pytest.mark.parametrize(
    ("notice_text", "expected_category"),
    [
        (
            "Amazon is visiting campus for software engineer hiring. Students with 7.5 CGPA must register on the placement portal.",
            "Placement",
        ),
        (
            "The end semester examination timetable for Computer Networks CIE and SEE is announced. Bring your hall ticket.",
            "Examination",
        ),
        (
            "Submit your NLP homework assignment PDF on the LMS portal before Friday at 5 PM.",
            "Assignment",
        ),
        (
            "A two-day hands-on workshop and technical bootcamp on Cloud Computing will be organized in Main Auditorium.",
            "Workshop",
        ),
        (
            "Applications are invited for the AICTE Pragati Scholarship merit fee concession scheme.",
            "Scholarship",
        ),
        (
            "The college library and hostel mess will remain closed on Sunday due to maintenance.",
            "General Announcement",
        ),
    ],
)
def test_predict_category_classifies_representative_notices(
    notice_text: str, expected_category: str
) -> None:
    result = predict_category(notice_text)
    assert result["category"] == expected_category
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_category_emits_low_confidence_warning() -> None:
    result = predict_category(
        "Please check the notice board for updates.",
        confidence_threshold=0.99,
    )
    assert result["warning"] is not None
    assert "Low classification confidence" in result["warning"]


def test_predict_category_rejects_empty_and_invalid_input() -> None:
    with pytest.raises(ValueError):
        predict_category("   ")
    with pytest.raises(TypeError):
        predict_category(None)  # type: ignore[arg-type]
