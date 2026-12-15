"""End-to-end integration tests IT01-IT20 covering pipeline, downloads, and errors."""

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from app import _decode_uploaded_txt
from src.config import MAX_INPUT_LENGTH, PROJECT_ROOT
from src.pipeline import NoticeAnalyzer
from src.report_generator import generate_csv_report, generate_pdf_report


@pytest.fixture(scope="module")
def analyzer() -> NoticeAnalyzer:
    return NoticeAnalyzer()


def test_it01_complete_placement_notice(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "Amazon will conduct a placement drive on 22 December 2026 at 10 AM in Seminar Hall 2.\n\n"
        "Students from CSE, ISE and ECE graduating in 2027 with a minimum CGPA of 7.5 and no active backlogs are eligible.\n\n"
        "Interested students must register before 18 December 2026 at 5 PM.\n\n"
        "Students must bring their college ID card and updated resume.\n\n"
        "Registration link: https://example.com/register"
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Placement"
    assert res["deadlines"][0]["date"] == "2026-12-18"
    assert res["deadlines"][0]["time"] == "17:00"
    assert res["event_dates"][0]["date"] == "2026-12-22"
    assert res["eligibility"]["minimum_cgpa"] == 7.5
    assert res["eligibility"]["eligible_branches"] == ["CSE", "ISE", "ECE"]
    assert res["eligibility"]["graduation_batches"] == [2027]
    assert res["eligibility"]["active_backlogs_allowed"] is False
    assert "College ID card" in res["required_documents"]
    assert "Resume" in res["required_documents"]
    assert res["links"] == ["https://example.com/register"]


def test_it02_complete_examination_notice(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "End semester examination for Computer Networks will be conducted on 21 December 2026 "
        "at 9:30 AM in Room No. 304. Carry your hall ticket and college ID card."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Examination"
    assert res["event_dates"][0]["type"] == "examination"
    assert res["event_dates"][0]["date"] == "2026-12-21"
    assert "Hall ticket" in res["required_documents"]


def test_it03_assignment_submission_notice(analyzer: NoticeAnalyzer) -> None:
    notice = "Submit the NLP assignment report before 19 December 2026 at 5 PM on https://lms.sit.ac.in/submit."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Assignment"
    assert res["deadlines"][0]["type"] == "assignment_submission"
    assert res["deadlines"][0]["date"] == "2026-12-19"


def test_it04_workshop_announcement(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "A hands-on workshop on Cloud Computing will be held on 24 December 2026 at 10 AM "
        "in Main Auditorium. Register before 20 December 2026."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Workshop"
    assert res["event_dates"][0]["type"] == "workshop"
    assert res["deadlines"][0]["type"] == "registration"


def test_it05_scholarship_announcement(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "Eligible 2027 batch students with at least 75% marks must submit scholarship applications "
        "before 25 December 2026. Bring Aadhaar card and marksheets."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "Scholarship"
    assert res["eligibility"]["minimum_percentage"] == 75.0
    assert "Aadhaar card" in res["required_documents"]


def test_it06_general_announcement(analyzer: NoticeAnalyzer) -> None:
    notice = "The Central Library will remain closed on 26 December 2026 for annual maintenance."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["category"] == "General Announcement"
    assert res["event_dates"][0]["type"] == "other"


def test_it07_multiple_deadlines(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "Register for the placement test before 18 December 2026 at 5 PM. "
        "Pay the exam fee by 22 December 2026."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert len(res["deadlines"]) == 2


def test_it08_missing_eligibility_criteria(analyzer: NoticeAnalyzer) -> None:
    notice = "The college canteen will close at 6 PM on 20 December 2026."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    elig = res["eligibility"]
    assert elig["minimum_cgpa"] is None
    assert elig["minimum_percentage"] is None
    assert elig["eligible_branches"] == []
    assert elig["graduation_batches"] == []
    assert elig["active_backlogs_allowed"] is None


def test_it09_multiple_required_actions(analyzer: NoticeAnalyzer) -> None:
    notice = "Students must register before 18 December 2026. Bring your college ID card and upload your resume."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert len(res["required_actions"]) == 3


def test_it10_relative_dates(analyzer: NoticeAnalyzer) -> None:
    notice = "Submit the lab record before tomorrow at 5 PM."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["deadlines"][0]["date"] == "2026-12-14"
    assert res["deadlines"][0]["time"] == "17:00"


def test_it11_prohibited_actions(analyzer: NoticeAnalyzer) -> None:
    notice = "Do not bring electronic devices into the exam hall."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert any(a["requirement_level"] == "prohibited" for a in res["required_actions"])


def test_it12_empty_input(analyzer: NoticeAnalyzer) -> None:
    with pytest.raises(ValueError):
        analyzer.analyze("   ")


def test_it13_very_long_notice(analyzer: NoticeAnalyzer) -> None:
    sentence = "Students must submit their NLP assignment before 18 December 2026. "
    valid_long = sentence * 200  # ~13,200 chars (< 20,000 limit)
    assert len(valid_long) <= MAX_INPUT_LENGTH
    res = analyzer.analyze(valid_long, reference_date="2026-12-13")
    assert res["category"] == "Assignment"

    too_long = sentence * 400
    assert len(too_long) > MAX_INPUT_LENGTH
    with pytest.raises(ValueError):
        analyzer.analyze(too_long)


def test_it14_invalid_cgpa_emits_warning_and_returns_none(analyzer: NoticeAnalyzer) -> None:
    notice = "Candidates with minimum CGPA of 12.5 must register before 20 December 2026."
    res = analyzer.analyze(notice, reference_date="2026-12-13")
    assert res["eligibility"]["minimum_cgpa"] is None
    assert any("CGPA" in w for w in res["warnings"])


def test_it15_it16_it17_json_csv_pdf_generation(analyzer: NoticeAnalyzer) -> None:
    notice = (
        "Amazon placement drive on 22 December 2026. Register before 18 December 2026 at "
        "https://example.com/register and bring your college ID card."
    )
    res = analyzer.analyze(notice, reference_date="2026-12-13")

    # IT15 JSON
    json_payload = json.dumps(res)
    parsed_back = json.loads(json_payload)
    assert parsed_back["category"] == "Placement"

    # IT16 CSV
    csv_bytes = generate_csv_report(res)
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert rows[0] == ["field_type", "value", "source_sentence"]
    assert len(rows) > 5

    # IT17 PDF
    pdf_bytes = generate_pdf_report(res, notice)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_it18_invalid_uploaded_file_validation() -> None:
    bad_ext = SimpleNamespace(name="notice.pdf", getvalue=lambda: b"%PDF-1.4")
    txt, err = _decode_uploaded_txt(bad_ext)
    assert txt is None and err is not None and ".txt" in err

    empty_file = SimpleNamespace(name="empty.txt", getvalue=lambda: b"")
    txt2, err2 = _decode_uploaded_txt(empty_file)
    assert txt2 is None and err2 is not None and "empty" in err2.lower()

    binary_file = SimpleNamespace(name="binary.txt", getvalue=lambda: b"abc\x00def")
    txt3, err3 = _decode_uploaded_txt(binary_file)
    assert txt3 is None and err3 is not None and "binary" in err3.lower()

    bad_encoding = SimpleNamespace(name="latin.txt", getvalue=lambda: b"\xff\xfe\xfd")
    txt4, err4 = _decode_uploaded_txt(bad_encoding)
    assert txt4 is None and err4 is not None and "encoding" in err4.lower()


def test_it19_missing_model_artifact_raises_clear_error(tmp_path: Path) -> None:
    missing_model = tmp_path / "missing_classifier.joblib"
    with pytest.raises(FileNotFoundError, match="train_model"):
        NoticeAnalyzer(model_path=missing_model)


def test_it20_missing_evaluation_results_handled_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    import ui.session as session_mod

    monkeypatch.setattr(session_mod, "load_classification_metrics", lambda: None)
    monkeypatch.setattr(session_mod, "load_model_comparison_df", lambda: None)
    monkeypatch.setattr(session_mod, "load_model_metadata", lambda: None)

    at = AppTest.from_file(PROJECT_ROOT / "pages" / "1_Model_Evaluation.py")
    at.run(timeout=30)
    assert not at.exception
    assert len(at.error) >= 1
    assert "missing" in at.error[0].value.lower()
