"""Unit tests for src.report_generator (PDF and CSV generation)."""

import base64
import csv
import io
import re
import zlib

import pytest

from src.pipeline import NoticeAnalyzer
from src.report_generator import generate_csv_report, generate_pdf_report


def _extract_pdf_stream_text(pdf_bytes: bytes) -> str:
    """Decode ReportLab ASCII85 + FlateDecode PDF content streams using Python stdlib."""
    chunks: list[str] = []
    for stream in re.findall(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        cleaned = stream.strip()
        try:
            if cleaned.endswith(b"~>"):
                raw_zlib = base64.a85decode(cleaned[:-2])
            else:
                raw_zlib = cleaned
            decoded = zlib.decompress(raw_zlib).decode("latin-1", errors="replace")
        except Exception:
            decoded = stream.decode("latin-1", errors="replace")
        chunks.append(decoded)
    return "\n".join(chunks)


def test_pdf_generation_signature_and_content() -> None:
    analyzer = NoticeAnalyzer()
    notice = (
        "Amazon will conduct a placement drive on 22 December 2026 at 10 AM in Seminar Hall 2. "
        "Students from CSE and ISE graduating in 2027 with minimum CGPA 7.5 must register before "
        "18 December 2026 at 5 PM via https://example.com/register. Bring your college ID card."
    )
    analysis = analyzer.analyze(notice, reference_date="2026-12-13")
    pdf_bytes = generate_pdf_report(analysis, notice)

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-128:]

    pdf_text = _extract_pdf_stream_text(pdf_bytes)
    assert "NoticeLens" in pdf_text
    assert "Placement" in pdf_text
    assert "2026-12-18" in pdf_text
    assert "Amazon" in pdf_text
    assert "College ID card" in pdf_text


def test_pdf_generation_multipage_for_long_notice() -> None:
    analyzer = NoticeAnalyzer()
    paragraph = (
        "Eligible CSE, ISE, and ECE students graduating in 2027 must submit their updated resume, "
        "semester marksheets, and college ID card before 22 December 2026 at https://example.com/apply. "
    )
    long_notice = paragraph * 35
    analysis = analyzer.analyze(long_notice, reference_date="2026-12-13")
    pdf_bytes = generate_pdf_report(analysis, long_notice)

    assert pdf_bytes.startswith(b"%PDF-")
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    assert page_count >= 2


def test_pdf_generation_handles_missing_fields_and_special_characters() -> None:
    minimal_analysis = {
        "category": "General Announcement",
        "confidence": 0.61,
        "entities": {
            "organizations": [],
            "persons": [],
            "dates": [],
            "times": [],
            "locations": [],
            "monetary_amounts": [],
        },
        "deadlines": [],
        "event_dates": [],
        "eligibility": {
            "minimum_cgpa": None,
            "minimum_percentage": None,
            "graduation_batches": [],
            "eligible_branches": [],
            "eligible_semesters": [],
            "degree_requirements": [],
            "active_backlogs_allowed": None,
        },
        "required_actions": [],
        "required_documents": [],
        "links": [],
        "email_addresses": [],
        "warnings": [],
        "processing_time_ms": 12.5,
    }
    tricky_notice = (
        "Fee <Rs. 500> & stipend ₹15,000 — check 'quotes' & \"tags\" <script>alert(1)</script>."
    )
    pdf_bytes = generate_pdf_report(minimal_analysis, tricky_notice)
    assert pdf_bytes.startswith(b"%PDF-")
    pdf_text = _extract_pdf_stream_text(pdf_bytes)
    assert "Not specified" in pdf_text
    assert "INR 15,000" in pdf_text


def test_csv_report_contains_expected_columns_and_fields() -> None:
    analyzer = NoticeAnalyzer()
    notice = "Submit the NLP assignment before 18 December 2026 at 5 PM via https://lms.sit.ac.in/nlp."
    analysis = analyzer.analyze(notice, reference_date="2026-12-13")
    csv_bytes = generate_csv_report(analysis)
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))

    assert rows[0] == ["field_type", "value", "source_sentence"]
    field_types = [r[0] for r in rows[1:]]
    assert "category" in field_types
    assert any(ft.startswith("deadline:") for ft in field_types)
    assert any(ft.startswith("action:") for ft in field_types)
    assert "link" in field_types


def test_report_generators_validate_input_types() -> None:
    with pytest.raises(TypeError):
        generate_pdf_report("not a dict", "text")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        generate_pdf_report({}, 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        generate_csv_report(["bad"])  # type: ignore[arg-type]
