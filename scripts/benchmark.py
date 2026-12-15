"""Benchmark NoticeAnalyzer inference latency across short, medium, and long notices."""

import ctypes
from datetime import datetime
import os
import platform
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.config import (
    BENCHMARK_RESULTS_PATH,
    CATEGORIES,
    DEFAULT_TIMEZONE,
    FILE_ENCODING,
    MODEL_METADATA_PATH,
    RAW_DATASET_PATH,
)
from src.pipeline import NoticeAnalyzer
from src.utils import read_json, write_json


def _get_total_ram_gb() -> float | None:
    """Query physical system memory in GB using OS APIs when available."""
    if os.name == "nt":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / (1024**3), 2)
    elif hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024**3), 2)
    return None


def _build_benchmark_inputs() -> list[dict[str, str]]:
    """Construct 36 realistic benchmark inputs spanning short, medium, and long notices."""
    short_notices = [
        ("Placement", "Infosys pre-placement talk is scheduled on 22 December 2026 at 10 AM."),
        ("Examination", "The Computer Networks examination will be held on 21 December 2026."),
        ("Assignment", "Submit the NLP assignment before Friday at 5 PM."),
        ("Workshop", "A cloud computing workshop will take place in Seminar Hall 2."),
        ("Scholarship", "Submit scholarship renewal forms before 25 December 2026."),
        ("General Announcement", "The college library will remain closed on Monday."),
        ("Placement", "TCS coding round starts at 9:30 AM on 19 December 2026 in Computer Lab 1."),
        ("Examination", "Carry your hall ticket and college ID card for tomorrow's CIE test."),
        ("Assignment", "Upload DBMS lab record PDF before 20 December 2026 at 5 PM."),
        ("Workshop", "Register for the IEEE Python bootcamp at https://events.sit.ac.in/py."),
        ("Scholarship", "NSP scholarship e-KYC verification closes on 28 December 2026."),
        ("General Announcement", "Hostel mess timings are extended till 9:30 PM on weekends."),
    ]

    medium_notices = [
        (
            "Placement",
            "Amazon will conduct a placement drive on 22 December 2026 at 10 AM in Seminar Hall 2. "
            "Students from CSE, ISE and ECE branches graduating in 2027 with a minimum CGPA of 7.5 "
            "and no active backlogs must register before 18 December 2026 at 5 PM via https://example.com/register.",
        ),
        (
            "Examination",
            "Examination Cell Notification: End semester theory examination for Natural Language Processing "
            "(S7CCSI03) will be conducted on 28 December 2026 at 9:30 AM in Room No. 304. "
            "Bring your hall ticket and college ID card. Do not bring smartwatches.",
        ),
        (
            "Assignment",
            "Attention 7th semester students: Upload your Machine Learning Module 4 assignment report "
            "and Python source code in PDF format via https://lms.sit.ac.in/ml before 20 December 2026 at 11:59 PM. "
            "Late submissions will not be evaluated.",
        ),
        (
            "Workshop",
            "Department of Computer Science and Engineering is organizing a hands-on workshop on "
            "Generative AI and Kubernetes on 24 December 2026 at 10:30 AM in Main Auditorium. "
            "Interested students must register before 20 December 2026 and bring personal laptops.",
        ),
        (
            "Scholarship",
            "Eligible 2027 batch B.E. students with minimum 75% aggregate and no active backlogs "
            "must submit SSP Post-Matric Scholarship applications before 25 December 2026 via "
            "https://scholarships.karnataka.gov.in. Bring Aadhaar card and marksheets for verification.",
        ),
        (
            "General Announcement",
            "Campus Wi-Fi and ERP portal maintenance will take place on 26 December 2026 from 2:00 PM "
            "to 5:00 PM. Students must return overdue Central Library books before 24 December 2026 "
            "and follow campus parking rules near Academic Block.",
        ),
        (
            "Placement",
            "Wipro Systems Engineer recruitment test for 2027 passing out batch requires minimum 6.5 CGPA "
            "and maximum one active backlog. Eligible CSE, ISE, ECE and EEE candidates must complete "
            "registration at https://placements.sit.ac.in/wipro before 19/12/2026.",
        ),
        (
            "Examination",
            "Practical viva-voce examination for Database Management Systems will be held in Computer Lab 3 "
            "on 23 December 2026 at 9:00 AM. Carry duly signed lab records and observation notebooks.",
        ),
        (
            "Assignment",
            "Mini-project Phase 1 evaluation for Software Engineering requires teams to submit signed abstracts, "
            "UML diagrams and dataset links at https://forms.gle/sePhase1 by 22 December 2026 at 5 PM.",
        ),
        (
            "Workshop",
            "Industry expert lecture on Cybersecurity and Ethical Hacking by Dr. Rajesh Kulkarni "
            "will be conducted on 29 December 2026 at 11:00 AM in Seminar Hall 1. Carry college ID cards.",
        ),
        (
            "Scholarship",
            "AICTE Pragati Scholarship document verification will be conducted in Academic Block on "
            "30 December 2026 at 10:00 AM. Bring income certificate, bonafide certificate and two passport-size photographs.",
        ),
        (
            "General Announcement",
            "Annual Sports Day volunteer registration is open for 5th, 6th and 7th semester students. "
            "Interested volunteers should submit their names at the Student Welfare Office before 21 December 2026.",
        ),
    ]

    long_notices: list[tuple[str, str]] = []
    if RAW_DATASET_PATH.exists():
        raw_df = pd.read_csv(RAW_DATASET_PATH, encoding=FILE_ENCODING)
        for cat in CATEGORIES:
            cat_samples = raw_df[raw_df["category"] == cat]["notice_text"].head(2).tolist()
            for sample_idx, sample in enumerate(cat_samples):
                expanded = (
                    f"{sample} "
                    "Additional Instructions: All participating students must carefully review every requirement, "
                    "keep their college ID card, updated resume, semester marksheets and passport-size photographs ready, "
                    "verify schedule updates on https://portal.sit.ac.in/notices, and direct urgent queries to "
                    f"helpdesk{sample_idx + 1}@sit.ac.in. Do not share portal credentials with unauthorized persons. "
                    "Candidates who have already completed verification need not submit duplicate forms."
                )
                long_notices.append((cat, expanded))
    else:
        for cat, text in medium_notices[:6]:
            long_notices.append((cat, f"{text} {text} Contact support@sit.ac.in for additional queries."))

    records: list[dict[str, str]] = []
    for tier, items in (
        ("short", short_notices),
        ("medium", medium_notices),
        ("long", long_notices),
    ):
        for cat, text in items:
            records.append({"tier": tier, "category": cat, "text": text})
    return records


def _summarize_times(values: list[float]) -> dict[str, float]:
    """Compute latency summary statistics in milliseconds."""
    arr = np.array(values, dtype=float)
    return {
        "count": int(len(arr)),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def run_benchmark() -> dict[str, Any]:
    """Execute warm-up + timed inference across short, medium, and long notices."""
    records = _build_benchmark_inputs()

    load_start = time.perf_counter()
    analyzer = NoticeAnalyzer()
    model_load_time_ms = round((time.perf_counter() - load_start) * 1000, 2)

    # Warm up spaCy, TF-IDF vectorizer, and dateparser regex caches before measuring
    warmup_start = time.perf_counter()
    analyzer.analyze(records[0]["text"], reference_date="2026-12-13")
    warmup_time_ms = round((time.perf_counter() - warmup_start) * 1000, 2)

    tier_times: dict[str, list[float]] = {"short": [], "medium": [], "long": []}
    all_times: list[float] = []
    char_counts: list[int] = []

    for rec in records:
        t0 = time.perf_counter()
        analyzer.analyze(rec["text"], reference_date="2026-12-13")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        tier_times[rec["tier"]].append(elapsed_ms)
        all_times.append(elapsed_ms)
        char_counts.append(len(rec["text"]))

    model_used = "Unknown"
    if MODEL_METADATA_PATH.exists():
        meta = read_json(MODEL_METADATA_PATH)
        model_used = str(meta.get("selected_algorithm", "Unknown"))

    payload: dict[str, Any] = {
        "benchmark_date": datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).isoformat(timespec="seconds"),
        "model_used": model_used,
        "num_evaluated_notices": len(records),
        "environment": {
            "python_version": sys.version.split()[0],
            "operating_system": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_logical_cores": os.cpu_count(),
            "total_ram_gb": _get_total_ram_gb(),
        },
        "model_load_time_ms": model_load_time_ms,
        "warmup_time_ms": warmup_time_ms,
        "overall_latency": _summarize_times(all_times),
        "latency_by_length_tier": {
            tier: _summarize_times(times) for tier, times in tier_times.items()
        },
        "average_input_chars": round(float(np.mean(char_counts)), 1),
    }
    write_json(payload, BENCHMARK_RESULTS_PATH)
    return payload


def main() -> None:
    """Run benchmark and print measured summary statistics."""
    res = run_benchmark()
    ov = res["overall_latency"]
    print(f"Benchmark complete ({res['num_evaluated_notices']} notices) -> {BENCHMARK_RESULTS_PATH}")
    print(f"Model load time: {res['model_load_time_ms']:.2f} ms (warm-up: {res['warmup_time_ms']:.2f} ms)")
    print(
        f"Overall per-notice latency -> min: {ov['min_ms']:.2f} ms | "
        f"mean: {ov['mean_ms']:.2f} ms | median: {ov['median_ms']:.2f} ms | "
        f"p95: {ov['p95_ms']:.2f} ms | max: {ov['max_ms']:.2f} ms"
    )
    for tier, stats in res["latency_by_length_tier"].items():
        print(
            f"  - {tier.title()} ({stats['count']} notices): "
            f"mean={stats['mean_ms']:.2f} ms, median={stats['median_ms']:.2f} ms, p95={stats['p95_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
