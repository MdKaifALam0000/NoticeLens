"""Unit tests for src.eligibility_extractor."""

from src.eligibility_extractor import (
    extract_eligibility,
    extract_eligibility_with_warnings,
)


def test_tc11_cgpa_extraction_formats() -> None:
    assert extract_eligibility("Candidates must have CGPA >= 7.5.")["minimum_cgpa"] == 7.5
    assert extract_eligibility("Students with 8.0 CGPA and above may apply.")["minimum_cgpa"] == 8.0
    assert extract_eligibility("Minimum CGPA of 6.75 is required.")["minimum_cgpa"] == 6.75


def test_tc12_percentage_extraction() -> None:
    res = extract_eligibility("Applicants need at least 60% marks in degree.")
    assert res["minimum_percentage"] == 60.0
    res2 = extract_eligibility("Students scoring 75% and above are eligible.")
    assert res2["minimum_percentage"] == 75.0


def test_tc13_graduation_batch_vs_event_year() -> None:
    text = (
        "Campus drive on 18 December 2026 for 2027 passing out batch "
        "and 2028 graduates."
    )
    res = extract_eligibility(text)
    assert res["graduation_batches"] == [2027, 2028]
    assert 2026 not in res["graduation_batches"]


def test_tc14_multiple_eligible_branches() -> None:
    text = (
        "Students from CSE, ISE and ECE branches graduating in 2027 "
        "with a minimum CGPA of 7.5 and no active backlogs are eligible."
    )
    res = extract_eligibility(text)
    assert res["eligible_branches"] == ["CSE", "ISE", "ECE"]
    assert res["graduation_batches"] == [2027]
    assert res["minimum_cgpa"] == 7.5
    assert res["active_backlogs_allowed"] is False


def test_branch_mentioned_only_as_venue_or_organizer_is_not_treated_as_eligible() -> None:
    text = (
        "A technical talk organized by the Department of ECE "
        "will be held in the CSE Seminar Hall on 20 December 2026."
    )
    res = extract_eligibility(text)
    assert res["eligible_branches"] == []


def test_tc15_backlog_restrictions() -> None:
    assert extract_eligibility("Candidates with no active backlogs can apply.")["active_backlogs_allowed"] is False
    assert extract_eligibility("Students with maximum two active backlogs may register.")["active_backlogs_allowed"] is True
    assert extract_eligibility("All students are invited to attend.")["active_backlogs_allowed"] is None


def test_semesters_and_degrees_extraction() -> None:
    text = "7th semester B.E. and B.Tech students of AIML branch are eligible."
    res = extract_eligibility(text)
    assert res["eligible_semesters"] == [7]
    assert res["degree_requirements"] == ["B.E.", "B.Tech"]
    assert res["eligible_branches"] == ["AIML"]


def test_invalid_out_of_range_cgpa_and_percentage_emit_warnings() -> None:
    elig, warnings = extract_eligibility_with_warnings(
        "Minimum CGPA of 12.5 and at least 110% marks required."
    )
    assert elig["minimum_cgpa"] is None
    assert elig["minimum_percentage"] is None
    assert len(warnings) == 2
