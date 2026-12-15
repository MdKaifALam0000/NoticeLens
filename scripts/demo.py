"""Command-line demonstration script for NoticeLens."""

import argparse
import json
import sys

from src.pipeline import NoticeAnalyzer

SAMPLE_NOTICES: list[dict[str, str]] = [
    {
        "label": "Placement",
        "text": (
            "Amazon will conduct a placement drive on 22 December 2026 at 10 AM in Seminar Hall 2. "
            "Students from CSE, ISE and ECE branches graduating in 2027 with a minimum CGPA of 7.5 "
            "and no active backlogs must register before 18 December 2026 at 5 PM via "
            "https://forms.example.com/amazon-drive. Bring your college ID card and updated resume."
        ),
    },
    {
        "label": "Examination",
        "text": (
            "The end semester examination for Natural Language Processing (S7CCSI03) will be conducted "
            "on 28 December 2026 at 9:30 AM in Room No. 304. Students must carry their hall ticket "
            "and college ID card. Do not bring electronic gadgets inside the examination hall."
        ),
    },
    {
        "label": "Assignment",
        "text": (
            "Submit the NLP assignment report on text preprocessing and NER before 18 December 2026 "
            "at 5 PM via https://lms.sit.ac.in/nlp-submit. Upload a single PDF file only."
        ),
    },
    {
        "label": "Workshop",
        "text": (
            "A hands-on workshop on Cloud Computing and Kubernetes will be conducted on 24 December 2026 "
            "at 10:30 AM in Main Auditorium. Interested 7th semester students must register before "
            "20 December 2026 at https://events.sit.ac.in/cloud-workshop."
        ),
    },
    {
        "label": "Scholarship",
        "text": (
            "Eligible 2027 batch students with a minimum percentage of 75% must submit SSP Post-Matric "
            "Scholarship applications before 25 December 2026. Bring your Aadhaar card, marksheets "
            "and income certificate for verification at Academic Block."
        ),
    },
    {
        "label": "General Announcement",
        "text": (
            "The Central Library will remain closed on 26 December 2026 for annual stock verification. "
            "Students must return overdue books before 24 December 2026."
        ),
    },
]


def _analyze_and_print(analyzer: NoticeAnalyzer, text: str, reference_date: str | None) -> None:
    """Analyze a single notice and print formatted JSON without raw tracebacks."""
    try:
        result = analyzer.analyze(text, reference_date=reference_date)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2, ensure_ascii=False))


def main() -> int:
    """Run CLI demo in single-notice, sample-suite, or interactive mode."""
    parser = argparse.ArgumentParser(
        description="NoticeLens CLI: Academic Notice Classification and Information Extraction"
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Raw academic notice text to analyze.",
    )
    parser.add_argument(
        "--reference-date",
        type=str,
        default=None,
        help="Optional reference date (YYYY-MM-DD) in Asia/Kolkata for relative dates.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive prompt to paste and analyze notices.",
    )
    args = parser.parse_args()

    try:
        analyzer = NoticeAnalyzer()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Initialization error: {exc}", file=sys.stderr)
        return 1

    if args.text is not None:
        _analyze_and_print(analyzer, args.text, args.reference_date)
        return 0

    if args.interactive:
        print("NoticeLens Interactive Mode (type 'quit' or press Ctrl+C to exit)")
        while True:
            try:
                user_text = input("\nEnter academic notice text:\n> ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting NoticeLens.")
                break
            if user_text.strip().lower() in {"quit", "exit"}:
                break
            _analyze_and_print(analyzer, user_text, args.reference_date)
        return 0

    print("NoticeLens Sample Demonstration (6 Academic Notice Categories)\n")
    for idx, sample in enumerate(SAMPLE_NOTICES, start=1):
        print(f"--- Sample {idx}: Expected Category = {sample['label']} ---")
        print(f"Input: {sample['text']}")
        print("Output:")
        _analyze_and_print(analyzer, sample["text"], args.reference_date)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
