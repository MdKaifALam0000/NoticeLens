"""End-to-end integration tests for src.pipeline.NoticeAnalyzer."""

import pytest

from src.config import MAX_INPUT_LENGTH
from src.pipeline import NoticeAnalyzer


@pytest.fixture(scope="module")
def analyzer() -> NoticeAnalyzer:
    """Create a single shared NoticeAnalyzer instance for pipeline tests."""
    return NoticeAnalyzer()


def test_tc01_valid_placement_notice(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "Amazon will conduct a placement drive on 22 December 2026 at 10 AM in Seminar Hall 2. "
        "Students from CSE, ISE and ECE branches graduating in 2027 with a minimum CGPA of 7.5 "
        "and no active backlogs must register before 18 December 2026 at 5 PM via "
        "https://forms.example.com/register. Bring your college ID card and updated resume."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Placement"
    assert res["confidence"] > 0.4
    assert "Amazon" in res["entities"]["organizations"]
    assert "Seminar Hall 2" in res["entities"]["locations"]
    assert res["deadlines"][0]["date"] == "2026-12-18"
    assert res["deadlines"][0]["time"] == "17:00"
    assert res["event_dates"][0]["date"] == "2026-12-22"
    assert res["eligibility"]["minimum_cgpa"] == 7.5
    assert res["eligibility"]["graduation_batches"] == [2027]
    assert res["eligibility"]["eligible_branches"] == ["CSE", "ISE", "ECE"]
    assert res["eligibility"]["active_backlogs_allowed"] is False
    assert "College ID card" in res["required_documents"]
    assert "Resume" in res["required_documents"]
    assert res["links"] == ["https://forms.example.com/register"]
    assert res["processing_time_ms"] >= 0


def test_tc02_valid_examination_notice(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "The end semester examination for Computer Networks will be conducted on "
        "21 December 2026 at 9:30 AM in Room No. 304. Carry your hall ticket and college ID card."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Examination"
    assert res["event_dates"][0]["type"] == "examination"
    assert res["event_dates"][0]["date"] == "2026-12-21"
    assert "Hall ticket" in res["required_documents"]


def test_tc03_valid_assignment_notice(analyzer: NoticeAnalyzer) -> None:
    notice = "Submit the NLP assignment before Friday at 5 PM via https://lms.sit.ac.in/nlp."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Assignment"
    assert res["deadlines"][0]["type"] == "assignment_submission"
    assert res["deadlines"][0]["date"] == "2026-12-18"
    assert res["deadlines"][0]["time"] == "17:00"
    assert res["links"] == ["https://lms.sit.ac.in/nlp"]


def test_tc04_valid_workshop_notice(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "A hands-on workshop on Cloud Computing will be conducted on 24 December 2026 "
        "in Seminar Hall 2. Interested students must register before 20 December 2026."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Workshop"
    assert res["event_dates"][0]["type"] == "workshop"
    assert res["deadlines"][0]["type"] == "registration"


def test_tc05_valid_scholarship_notice(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "Eligible students with minimum 75% marks must submit SSP Post-Matric Scholarship "
        "applications before 25 December 2026. Attach your Aadhaar card and marksheets."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Scholarship"
    assert res["eligibility"]["minimum_percentage"] == 75.0
    assert res["deadlines"][0]["date"] == "2026-12-25"
    assert "Aadhaar card" in res["required_documents"]
    assert "Marksheets" in res["required_documents"]


def test_tc06_general_announcement(analyzer: NoticeAnalyzer) -> None:
    notice = "The college library will remain closed on Monday for maintenance."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "General Announcement"
    assert res["deadlines"] == []
    assert res["event_dates"][0]["date"] == "2026-12-14"


def test_tc07_empty_and_whitespace_input_raises_error(analyzer: NoticeAnalyzer) -> None:
    with pytest.raises(ValueError):
        analyzer.analyze("")
    with pytest.raises(ValueError):
        analyzer.analyze("   \n\t   ")


def test_tc08_invalid_input_type_and_oversized_input(analyzer: NoticeAnalyzer) -> None:
    with pytest.raises(TypeError):
        analyzer.analyze(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyzer.analyze(12345)  # type: ignore[arg-type]
    oversized = "Notice text " * (MAX_INPUT_LENGTH // 10)
    with pytest.raises(ValueError):
        analyzer.analyze(oversized)


def test_mixed_language_notice_returns_warning(analyzer: NoticeAnalyzer) -> None:
    notice = "Examination notice: परीक्षा सूचना 21 December 2026 को होगी."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert any("mixed-language" in w.lower() or "non-english" in w.lower() for w in res["warnings"])


def test_notice_without_dates_eligibility_or_actions(analyzer: NoticeAnalyzer) -> None:
    notice = "The campus fountain near the central garden has been repaired."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    expected_keys = {
        "category",
        "confidence",
        "entities",
        "deadlines",
        "event_dates",
        "eligibility",
        "required_actions",
        "required_documents",
        "links",
        "email_addresses",
        "warnings",
        "processing_time_ms",
    }
    assert expected_keys == set(res.keys())
    assert res["deadlines"] == []
    assert res["event_dates"] == []
    assert res["required_actions"] == []
    assert res["eligibility"]["minimum_cgpa"] is None
