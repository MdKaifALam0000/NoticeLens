"""Unit tests for src.entity_extractor."""

import pytest

from src.entity_extractor import extract_entities


def test_extract_entities_placement_example() -> None:
    text = "Amazon will conduct a placement drive on 18 December 2026 at 10 AM in Seminar Hall 2."
    entities = extract_entities(text)
    assert "Amazon" in entities["organizations"]
    assert "18 December 2026" in entities["dates"]
    assert "10 AM" in entities["times"]
    assert "Seminar Hall 2" in entities["locations"]
    assert "Seminar Hall 2" not in entities["organizations"]


def test_extract_entities_academic_locations_and_rooms() -> None:
    text = (
        "Report at Computer Lab 3 or Room No. 204 near the Placement Cell "
        "before proceeding to the Main Auditorium."
    )
    entities = extract_entities(text)
    loc_lower = [loc.lower() for loc in entities["locations"]]
    assert any("computer lab 3" in loc for loc in loc_lower)
    assert any("room no. 204" in loc for loc in loc_lower)
    assert any("placement cell" in loc for loc in loc_lower)
    assert any("main auditorium" in loc for loc in loc_lower)


def test_extract_entities_monetary_and_persons() -> None:
    text = (
        "Dr. Rajesh Kulkarni announced the merit grant of Rs. 50,000 "
        "and a placement package of 12.0 LPA."
    )
    entities = extract_entities(text)
    assert any("Rajesh Kulkarni" in p for p in entities["persons"])
    assert any("50,000" in m for m in entities["monetary_amounts"])
    assert any("12.0 LPA" in m for m in entities["monetary_amounts"])


def test_extract_entities_deduplicates_preserving_order() -> None:
    text = (
        "Infosys and TCS are hiring. Infosys will visit Seminar Hall 1, "
        "and later TCS will return to Seminar Hall 1."
    )
    entities = extract_entities(text)
    assert entities["organizations"] == ["Infosys", "TCS"]
    assert entities["locations"] == ["Seminar Hall 1"]


def test_extract_entities_filters_academic_false_org_tokens() -> None:
    text = "CSE and ISE students with 7.5 CGPA must carry their ID card."
    entities = extract_entities(text)
    for noise in ("CSE", "ISE", "CGPA", "ID"):
        assert noise not in entities["organizations"]


def test_extract_entities_invalid_input() -> None:
    with pytest.raises(ValueError):
        extract_entities("")
    with pytest.raises(TypeError):
        extract_entities(42)  # type: ignore[arg-type]
