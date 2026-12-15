"""Unit tests for src.deadline_extractor."""

import pytest

from src.deadline_extractor import extract_deadlines_and_events


def test_tc19_event_date_versus_deadline_distinction() -> None:
    text = (
        "The placement drive will be conducted on 22 December 2026. "
        "Students must register before 18 December 2026 at 5 PM."
    )
    result = extract_deadlines_and_events(text, reference_date="2026-12-13")
    assert len(result["deadlines"]) == 1
    assert result["deadlines"][0]["type"] == "registration"
    assert result["deadlines"][0]["date"] == "2026-12-18"
    assert result["deadlines"][0]["time"] == "17:00"
    assert "source_sentence" in result["deadlines"][0]

    assert len(result["event_dates"]) == 1
    assert result["event_dates"][0]["type"] == "placement"
    assert result["event_dates"][0]["date"] == "2026-12-22"
    assert result["event_dates"][0]["time"] is None


def test_tc09_multiple_deadlines_in_notice() -> None:
    text = (
        "Students must submit the assignment before 18 December 2026 at 5 PM. "
        "Additionally, pay the exam fee by 23/12/2026."
    )
    result = extract_deadlines_and_events(text, reference_date="2026-12-13")
    assert len(result["deadlines"]) == 2
    assert result["deadlines"][0]["date"] == "2026-12-18"
    assert result["deadlines"][0]["time"] == "17:00"
    assert result["deadlines"][1]["date"] == "2026-12-23"
    assert result["deadlines"][1]["type"] == "payment"


def test_tc10_missing_deadline() -> None:
    text = "The college canteen will serve snacks in the evening."
    result = extract_deadlines_and_events(text, reference_date="2026-12-13")
    assert result["deadlines"] == []
    assert result["event_dates"] == []


@pytest.mark.parametrize(
    ("text", "expected_date", "expected_time"),
    [
        ("Register before 18 December 2026 at 5 PM.", "2026-12-18", "17:00"),
        ("Register before December 18, 2026 at 05:00 PM.", "2026-12-18", "17:00"),
        ("Register by 05/06/2026 at 17:00.", "2026-06-05", "17:00"),
        ("Register by 18-12-2026.", "2026-12-18", None),
        ("Submit before 2026-12-18.", "2026-12-18", None),
    ],
)
def test_supported_date_and_time_formats_with_indian_dmy(
    text: str, expected_date: str, expected_time: str | None
) -> None:
    result = extract_deadlines_and_events(text, reference_date="2026-01-01")
    assert len(result["deadlines"]) == 1
    assert result["deadlines"][0]["date"] == expected_date
    assert result["deadlines"][0]["time"] == expected_time


def test_tc18_relative_dates_asia_kolkata() -> None:
    # Reference 2026-12-13 is a Sunday
    text_tomorrow = "Submit your resume before tomorrow at 5 PM."
    res_tomorrow = extract_deadlines_and_events(text_tomorrow, reference_date="2026-12-13")
    assert res_tomorrow["deadlines"][0]["date"] == "2026-12-14"
    assert res_tomorrow["deadlines"][0]["time"] == "17:00"

    text_monday = "The college library will remain closed on next Monday."
    res_monday = extract_deadlines_and_events(text_monday, reference_date="2026-12-13")
    assert res_monday["event_dates"][0]["date"] == "2026-12-14"


def test_unresolvable_date_preserves_expression_and_warns() -> None:
    text = "Submit the form before end of this month."
    result = extract_deadlines_and_events(text, reference_date="2026-12-13")
    assert len(result["deadlines"]) == 1
    assert result["deadlines"][0]["date"] is None
    assert result["deadlines"][0]["original_expression"].lower() == "end of this month"
    assert any("end of this month" in w.lower() for w in result["warnings"])


def test_cancelled_event_is_excluded_with_warning() -> None:
    text = "The placement drive scheduled on 22 December 2026 has been cancelled."
    result = extract_deadlines_and_events(text, reference_date="2026-12-13")
    assert result["event_dates"] == []
    assert any("cancellation" in w.lower() for w in result["warnings"])


def test_single_sentence_with_both_event_and_deadline() -> None:
    text = (
        "Wipro coding test will be held on 24 December 2026 and "
        "students must register before 19 December 2026."
    )
    result = extract_deadlines_and_events(text, reference_date="2026-12-13")
    assert len(result["event_dates"]) == 1
    assert result["event_dates"][0]["date"] == "2026-12-24"
    assert len(result["deadlines"]) == 1
    assert result["deadlines"][0]["date"] == "2026-12-19"
