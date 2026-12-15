"""Streamlit AppTest verification for app.py and multi-page views."""

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT

APP_PATH = PROJECT_ROOT / "app.py"
EVAL_PAGE_PATH = PROJECT_ROOT / "pages" / "1_Model_Evaluation.py"
DATASET_PAGE_PATH = PROJECT_ROOT / "pages" / "2_Dataset_Explorer.py"
ABOUT_PAGE_PATH = PROJECT_ROOT / "pages" / "3_About_Project.py"


def test_app_loads_with_title_and_input_controls() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    assert not at.exception
    assert any("NoticeLens" in t.value for t in at.title)
    assert len(at.text_area) == 1
    button_labels = [b.label for b in at.button]
    assert "Analyze Notice" in button_labels
    assert "Clear" in button_labels
    assert "Load Sample" in button_labels


def test_load_sample_and_analyze_notice_flow() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)

    load_btn = [b for b in at.button if b.label == "Load Sample"][0]
    load_btn.click().run(timeout=30)
    assert not at.exception
    assert "Amazon will conduct a placement drive" in at.text_area[0].value

    analyze_btn = [b for b in at.button if b.label == "Analyze Notice"][0]
    analyze_btn.click().run(timeout=30)
    assert not at.exception

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Category"] == "Placement"
    assert int(metric_values["Deadlines"]) >= 1
    assert int(metric_values["Required Actions"]) >= 1

    assert len(at.get("download_button")) == 3


def test_empty_notice_shows_validation_error() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    at.text_area[0].set_value("   ")
    analyze_btn = [b for b in at.button if b.label == "Analyze Notice"][0]
    analyze_btn.click().run(timeout=30)
    assert not at.exception
    assert len(at.error) >= 1


def test_clear_button_resets_input_and_previous_results() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    at.text_area[0].set_value(
        "Submit the NLP assignment before 18 December 2026 at 5 PM."
    )
    analyze_btn = [b for b in at.button if b.label == "Analyze Notice"][0]
    analyze_btn.click().run(timeout=30)
    assert at.session_state["analysis_result"] is not None

    clear_btn = [b for b in at.button if b.label == "Clear"][0]
    clear_btn.click().run(timeout=30)
    assert not at.exception
    assert at.text_area[0].value == ""
    assert at.session_state["analysis_result"] is None


def test_action_checklist_updates_without_mutating_original_analysis() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    at.text_area[0].set_value(
        "Students must register before 18 December 2026 and bring your college ID card."
    )
    analyze_btn = [b for b in at.button if b.label == "Analyze Notice"][0]
    analyze_btn.click().run(timeout=30)

    original_actions = list(at.session_state["analysis_result"]["required_actions"])
    assert len(at.checkbox) >= 1
    at.checkbox[0].check().run(timeout=30)
    assert not at.exception
    assert at.session_state["action_checklist"][0] is True
    assert at.session_state["analysis_result"]["required_actions"] == original_actions


def test_model_evaluation_page_loads_successfully() -> None:
    at = AppTest.from_file(EVAL_PAGE_PATH)
    at.run(timeout=30)
    assert not at.exception
    assert any("Model Evaluation" in t.value for t in at.title)
    assert len(at.dataframe) >= 3


def test_dataset_explorer_page_loads_and_handles_missing_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = AppTest.from_file(DATASET_PAGE_PATH)
    at.run(timeout=30)
    assert not at.exception
    assert any("Dataset Explorer" in t.value for t in at.title)
    assert len(at.dataframe) >= 1

    import ui.session as session_mod

    monkeypatch.setattr(session_mod, "load_raw_dataset", lambda: None)
    at_missing = AppTest.from_file(DATASET_PAGE_PATH)
    at_missing.run(timeout=30)
    assert not at_missing.exception
    assert len(at_missing.error) >= 1


def test_about_project_page_loads_successfully() -> None:
    at = AppTest.from_file(ABOUT_PAGE_PATH)
    at.run(timeout=30)
    assert not at.exception
    assert any("About NoticeLens" in t.value for t in at.title)
