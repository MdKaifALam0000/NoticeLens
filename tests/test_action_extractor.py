"""Unit tests for src.action_extractor and src.link_extractor."""

from src.action_extractor import extract_actions, extract_required_documents
from src.link_extractor import extract_links


def test_tc16_multiple_required_actions_in_notice() -> None:
    text = (
        "Students must register before 18 December. "
        "Bring your college ID card and submit your updated resume."
    )
    actions = extract_actions(text)
    action_texts = [a["action"].lower() for a in actions]
    assert len(actions) == 3
    assert any("register before 18 december" in t for t in action_texts)
    assert any("bring your college id card" in t for t in action_texts)
    assert any("submit your updated resume" in t for t in action_texts)
    assert actions[0]["action_type"] == "registration"
    assert actions[0]["requirement_level"] == "required"


def test_requirement_levels_recommended_and_requested() -> None:
    text = (
        "Students should attend the briefing tomorrow. "
        "All applicants are requested to verify their details."
    )
    actions = extract_actions(text)
    levels = [a["requirement_level"] for a in actions]
    assert "recommended" in levels
    assert "requested" in levels


def test_tc20_negative_prohibited_instructions() -> None:
    text = "Do not bring electronic devices. Students must not use mobile phones in the hall."
    actions = extract_actions(text)
    assert len(actions) >= 2
    for action in actions:
        assert action["requirement_level"] == "prohibited"
        assert action["action_type"] == "prohibition"


def test_required_documents_extraction() -> None:
    text = (
        "Carry your resume, college ID card, Aadhaar card, semester marksheets, "
        "bonafide certificate, two passport-size photographs and filled application form."
    )
    docs = extract_required_documents(text)
    assert docs == [
        "Resume",
        "College ID card",
        "Aadhaar card",
        "Marksheets",
        "Certificates",
        "Passport-size photographs",
        "Application forms",
    ]


def test_completed_cancelled_and_exempt_statements_ignored() -> None:
    text = (
        "The workshop was conducted yesterday. "
        "Students who have already registered need not apply again."
    )
    assert extract_actions(text) == []


def test_descriptive_non_student_statements_ignored() -> None:
    text = (
        "Infosys is a global leader in consulting. "
        "The library holds over fifty thousand engineering textbooks."
    )
    assert extract_actions(text) == []


def test_tc17_link_and_email_extraction_strips_trailing_punctuation() -> None:
    text = (
        "Register at https://forms.example.com/register, or check http://sit.ac.in/notices. "
        "Contact placement@example.com."
    )
    result = extract_links(text)
    assert result["links"] == [
        "https://forms.example.com/register",
        "http://sit.ac.in/notices",
    ]
    assert result["email_addresses"] == ["placement@example.com"]


def test_actions_preserve_source_sentence() -> None:
    text = "Upload your project report before Friday."
    actions = extract_actions(text)
    assert len(actions) == 1
    assert actions[0]["source_sentence"] == text
