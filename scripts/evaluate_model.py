"""Evaluate classification models on held-out test set and benchmark IE extractors."""

import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.classifier import (
    build_candidate_pipelines,
    create_stratified_group_splits,
    load_model,
    prepare_processed_dataset,
)
from src.config import (
    BRANCH_ALIASES,
    CATEGORIES,
    CLASSIFICATION_METRICS_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DOCUMENT_PATTERNS,
    EVALUATION_SUMMARY_PATH,
    EXTRACTION_METRICS_PATH,
    EXTRACTION_TEST_CASES_PATH,
    FILE_ENCODING,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROCESSED_DATASET_PATH,
    RANDOM_SEED,
    RAW_DATASET_PATH,
)
from src.pipeline import NoticeAnalyzer
from src.utils import ensure_directory, read_json, write_json


def _normalize_match_text(value: Any) -> str:
    """Normalize string values for deterministic exact-match comparison."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(".,;:!?")


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    """Compute precision, recall, F1, and support counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def _match_multiset(
    predicted_items: list[Any],
    expected_items: list[Any],
) -> tuple[int, int, int]:
    """Match normalized items one-to-one without double-counting duplicates."""
    remaining_expected = list(expected_items)
    tp = 0
    for pred in predicted_items:
        if pred in remaining_expected:
            tp += 1
            remaining_expected.remove(pred)
    fp = len(predicted_items) - tp
    fn = len(remaining_expected)
    return tp, fp, fn


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    selected_algorithm: str,
    accuracy: float,
    macro_f1: float,
    output_path: Path,
) -> None:
    """Generate and save a clean confusion matrix PNG using Matplotlib."""
    ensure_directory(output_path.parent)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    short_labels = [
        lbl.replace("General Announcement", "General\nAnnouncement")
        for lbl in labels
    ]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        ylabel="True Category",
        xlabel="Predicted Category",
        title=(
            f"NoticeLens Confusion Matrix ({selected_algorithm})\n"
            f"Test Accuracy: {accuracy:.2%} | Macro F1: {macro_f1:.4f}"
        ),
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                format(cm[row, col], "d"),
                ha="center",
                va="center",
                color="white" if cm[row, col] > thresh else "black",
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_classification(seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Evaluate all three classifiers on the held-out test split and save reports."""
    if PROCESSED_DATASET_PATH.exists():
        df = pd.read_csv(PROCESSED_DATASET_PATH, encoding=FILE_ENCODING)
    else:
        df = prepare_processed_dataset(RAW_DATASET_PATH, PROCESSED_DATASET_PATH)

    train_df, val_df, test_df = create_stratified_group_splits(df, seed=seed)
    X_train = train_df["processed_text"]
    y_train = train_df["category"]
    X_test = test_df["processed_text"]
    y_test = test_df["category"]

    metadata = read_json(MODEL_METADATA_PATH)
    selected_algorithm = str(metadata["selected_algorithm"])
    saved_model = load_model(MODEL_PATH)

    pipelines = build_candidate_pipelines(seed=seed)
    comparison_rows: list[dict[str, Any]] = []
    detailed_results: dict[str, Any] = {}
    selected_preds: np.ndarray | None = None

    for algo_name, pipeline in pipelines.items():
        if algo_name == selected_algorithm:
            preds = saved_model.predict(X_test)
        else:
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

        if algo_name == selected_algorithm:
            selected_preds = preds

        acc = float(accuracy_score(y_test, preds))
        macro_p = float(precision_score(y_test, preds, average="macro", zero_division=0))
        macro_r = float(recall_score(y_test, preds, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

        p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
            y_test, preds, labels=CATEGORIES, zero_division=0
        )
        per_category = {
            cat: {
                "precision": round(float(p_cls[i]), 4),
                "recall": round(float(r_cls[i]), 4),
                "f1_score": round(float(f1_cls[i]), 4),
                "support": int(sup_cls[i]),
            }
            for i, cat in enumerate(CATEGORIES)
        }
        cm = confusion_matrix(y_test, preds, labels=CATEGORIES)

        comparison_rows.append(
            {
                "Algorithm": algo_name,
                "Accuracy": round(acc, 4),
                "Precision": round(macro_p, 4),
                "Recall": round(macro_r, 4),
                "F1-score": round(macro_f1, 4),
            }
        )
        detailed_results[algo_name] = {
            "accuracy": round(acc, 4),
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_category": per_category,
            "confusion_matrix": cm.tolist(),
        }

    assert selected_preds is not None
    selected_summary = detailed_results[selected_algorithm]
    selected_cm = np.array(selected_summary["confusion_matrix"])

    # Save model_comparison.csv
    ensure_directory(MODEL_COMPARISON_PATH.parent)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False, encoding=FILE_ENCODING)

    # Save classification_metrics.json
    metrics_payload = {
        "selected_algorithm": selected_algorithm,
        "dataset_splits": {
            "train_size": int(len(train_df)),
            "validation_size": int(len(val_df)),
            "test_size": int(len(test_df)),
        },
        "categories": CATEGORIES,
        "test_results": detailed_results,
        "generalization_note": (
            "These metrics are measured on a synthetic held-out partition with unseen "
            "template groups. Synthetic dataset performance may not directly generalize "
            "to real-world college notices containing informal phrasing, typos, or regional abbreviations."
        ),
    }
    write_json(metrics_payload, CLASSIFICATION_METRICS_PATH)

    # Save confusion_matrix.png
    _save_confusion_matrix_plot(
        cm=selected_cm,
        labels=CATEGORIES,
        selected_algorithm=selected_algorithm,
        accuracy=selected_summary["accuracy"],
        macro_f1=selected_summary["macro_f1"],
        output_path=CONFUSION_MATRIX_PATH,
    )

    # Save classification_report.txt
    cls_report_str = classification_report(
        y_test,
        selected_preds,
        labels=CATEGORIES,
        digits=4,
        zero_division=0,
    )
    report_lines = [
        "NoticeLens Classification Evaluation Report",
        "=" * 44,
        f"Selected Algorithm (via validation macro F1): {selected_algorithm}",
        f"Train Size: {len(train_df)} | Validation Size: {len(val_df)} | Test Size: {len(test_df)}",
        "",
        "Model Comparison on Held-Out Test Set:",
        comparison_df.to_string(index=False),
        "",
        f"Detailed Per-Category Report ({selected_algorithm}):",
        cls_report_str,
        "Confusion Matrix (rows=True, cols=Predicted):",
        pd.DataFrame(selected_cm, index=CATEGORIES, columns=CATEGORIES).to_string(),
        "",
        "Note on Generalization:",
        metrics_payload["generalization_note"],
        "",
    ]
    CLASSIFICATION_REPORT_PATH.write_text("\n".join(report_lines), encoding=FILE_ENCODING)

    return metrics_payload


_BASELINE_DATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("iso", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("dmy", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b")),
    (
        "dmy_text",
        re.compile(
            r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mdy_text",
        re.compile(
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s*\d{4}\b",
            re.IGNORECASE,
        ),
    ),
]
_BASELINE_ACTION_KEYWORDS: tuple[str, ...] = (
    "register",
    "apply",
    "submit",
    "upload",
    "attend",
    "bring",
    "carry",
    "pay",
    "complete",
    "fill",
)


def keyword_baseline_extract(notice_text: str, reference_date: str = "2026-12-13") -> dict[str, Any]:
    """Simple keyword + regex baseline without NER, dependency parsing, or context distinction."""
    del reference_date  # Baseline does not resolve relative dates
    text_low = notice_text.lower()

    # 1. Basic date regex without contextual deadline/event distinction
    matched_dates: list[str] = []
    for kind, pattern in _BASELINE_DATE_PATTERNS:
        for raw in pattern.findall(notice_text):
            parsed_iso: str | None = None
            if kind == "iso":
                parsed_iso = raw
            elif kind == "dmy":
                for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
                    try:
                        parsed_iso = pd.to_datetime(raw, format=fmt).strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        continue
            elif kind == "dmy_text":
                try:
                    parsed_iso = pd.to_datetime(raw, format="%d %B %Y").strftime("%Y-%m-%d")
                except ValueError:
                    parsed_iso = None
            elif kind == "mdy_text":
                try:
                    parsed_iso = pd.to_datetime(raw, format="%B %d, %Y").strftime("%Y-%m-%d")
                except ValueError:
                    parsed_iso = None
            if parsed_iso and parsed_iso not in matched_dates:
                matched_dates.append(parsed_iso)

    is_deadline_notice = any(
        kw in text_low for kw in ("before", "deadline", "last date", "due")
    )
    deadlines = (
        [{"type": "deadline", "date": d, "time": None} for d in matched_dates]
        if is_deadline_notice
        else []
    )
    event_dates = (
        []
        if is_deadline_notice
        else [{"type": "other", "date": d, "time": None} for d in matched_dates]
    )

    # 2. Basic regex eligibility without context gating
    cgpa_match = re.search(r"cgpa[^\d]{0,10}(\d+(?:\.\d+)?)", text_low)
    min_cgpa = float(cgpa_match.group(1)) if cgpa_match else None
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text_low)
    min_pct = float(pct_match.group(1)) if pct_match else None
    batches = [int(y) for y in re.findall(r"\b(202\d)\b", notice_text)]
    branches: list[str] = []
    for code in BRANCH_ALIASES:
        if re.search(rf"\b{re.escape(code)}\b", notice_text):
            branches.append(code)
    backlogs = False if "no active backlogs" in text_low else None

    # 3. Basic sentence-level keyword action scan (no dependency parsing or negation handling)
    actions: list[dict[str, str]] = []
    for chunk in re.split(r"[.\n]+", notice_text):
        stripped = chunk.strip()
        if not stripped:
            continue
        if any(re.search(rf"\b{kw}\b", stripped.lower()) for kw in _BASELINE_ACTION_KEYWORDS):
            actions.append({"action": stripped, "requirement_level": "instruction"})

    # 4. Basic document and URL regex (without trailing punctuation cleanup)
    docs: list[str] = []
    for doc_name, pats in DOCUMENT_PATTERNS.items():
        if any(re.search(pat, notice_text, re.IGNORECASE) for pat in pats):
            docs.append(doc_name)
    links = re.findall(r"https?://\S+", notice_text)

    return {
        "deadlines": deadlines,
        "event_dates": event_dates,
        "eligibility": {
            "minimum_cgpa": min_cgpa,
            "minimum_percentage": min_pct,
            "graduation_batches": list(dict.fromkeys(batches)),
            "eligible_branches": branches,
            "eligible_semesters": [],
            "degree_requirements": [],
            "active_backlogs_allowed": backlogs,
        },
        "required_actions": actions,
        "required_documents": docs,
        "links": links,
    }


def _score_extractor_cases(
    cases: list[dict[str, Any]],
    predictor_fn: Any,
    collect_failures: bool = False,
) -> dict[str, Any]:
    """Score any extraction predictor against benchmark cases using identical rules."""
    counts = {
        "deadlines": {"tp": 0, "fp": 0, "fn": 0},
        "event_dates": {"tp": 0, "fp": 0, "fn": 0},
        "eligibility": {"tp": 0, "fp": 0, "fn": 0},
        "required_actions": {"tp": 0, "fp": 0, "fn": 0},
        "required_documents": {"tp": 0, "fp": 0, "fn": 0},
        "links": {"tp": 0, "fp": 0, "fn": 0},
    }
    single_field_correct = {
        "minimum_cgpa": 0,
        "minimum_percentage": 0,
        "active_backlogs_allowed": 0,
    }
    failure_examples: list[dict[str, Any]] = []

    for case in cases:
        case_id = case["case_id"]
        notice_text = case["notice_text"]
        ref_date = case.get("reference_date", "2026-12-13")
        expected = case["expected"]

        pred = predictor_fn(notice_text, ref_date)

        # 1. Deadlines: normalized (type, date, time)
        pred_deadlines = [
            (
                _normalize_match_text(d.get("type")),
                _normalize_match_text(d.get("date") or d.get("original_expression")),
                _normalize_match_text(d.get("time")),
            )
            for d in pred["deadlines"]
        ]
        exp_deadlines = [
            (
                _normalize_match_text(d.get("type")),
                _normalize_match_text(d.get("date")),
                _normalize_match_text(d.get("time")),
            )
            for d in expected.get("deadlines", [])
        ]
        tp, fp, fn = _match_multiset(pred_deadlines, exp_deadlines)
        counts["deadlines"]["tp"] += tp
        counts["deadlines"]["fp"] += fp
        counts["deadlines"]["fn"] += fn

        # 2. Event dates: normalized (type, date, time)
        pred_events = [
            (
                _normalize_match_text(e.get("type")),
                _normalize_match_text(e.get("date") or e.get("original_expression")),
                _normalize_match_text(e.get("time")),
            )
            for e in pred["event_dates"]
        ]
        exp_events = [
            (
                _normalize_match_text(e.get("type")),
                _normalize_match_text(e.get("date")),
                _normalize_match_text(e.get("time")),
            )
            for e in expected.get("event_dates", [])
        ]
        tp_e, fp_e, fn_e = _match_multiset(pred_events, exp_events)
        counts["event_dates"]["tp"] += tp_e
        counts["event_dates"]["fp"] += fp_e
        counts["event_dates"]["fn"] += fn_e

        # 3. Eligibility (single-value exact match + normalized item PRF)
        pred_elig = pred["eligibility"]
        exp_elig = expected.get("eligibility", {})

        for single_key in ("minimum_cgpa", "minimum_percentage", "active_backlogs_allowed"):
            p_val = pred_elig.get(single_key)
            e_val = exp_elig.get(single_key)
            if p_val == e_val:
                single_field_correct[single_key] += 1
            if p_val is not None and e_val is not None:
                if p_val == e_val:
                    counts["eligibility"]["tp"] += 1
                else:
                    counts["eligibility"]["fp"] += 1
                    counts["eligibility"]["fn"] += 1
            elif p_val is not None and e_val is None:
                counts["eligibility"]["fp"] += 1
            elif p_val is None and e_val is not None:
                counts["eligibility"]["fn"] += 1

        for list_key in (
            "graduation_batches",
            "eligible_branches",
            "eligible_semesters",
            "degree_requirements",
        ):
            p_items = [_normalize_match_text(x) for x in pred_elig.get(list_key, [])]
            e_items = [_normalize_match_text(x) for x in exp_elig.get(list_key, [])]
            tp_l, fp_l, fn_l = _match_multiset(p_items, e_items)
            counts["eligibility"]["tp"] += tp_l
            counts["eligibility"]["fp"] += fp_l
            counts["eligibility"]["fn"] += fn_l

        # 4. Required actions: normalized (action_text, requirement_level)
        pred_actions = [
            (
                _normalize_match_text(a.get("action")),
                _normalize_match_text(a.get("requirement_level")),
            )
            for a in pred["required_actions"]
        ]
        exp_actions = [
            (
                _normalize_match_text(a.get("action")),
                _normalize_match_text(a.get("requirement_level")),
            )
            for a in expected.get("required_actions", [])
        ]
        tp_a, fp_a, fn_a = _match_multiset(pred_actions, exp_actions)
        counts["required_actions"]["tp"] += tp_a
        counts["required_actions"]["fp"] += fp_a
        counts["required_actions"]["fn"] += fn_a

        # 5. Required documents
        pred_docs = [_normalize_match_text(d) for d in pred["required_documents"]]
        exp_docs = [_normalize_match_text(d) for d in expected.get("required_documents", [])]
        tp_d, fp_d, fn_d = _match_multiset(pred_docs, exp_docs)
        counts["required_documents"]["tp"] += tp_d
        counts["required_documents"]["fp"] += fp_d
        counts["required_documents"]["fn"] += fn_d

        # 6. Links
        pred_links = [_normalize_match_text(u) for u in pred["links"]]
        exp_links = [_normalize_match_text(u) for u in expected.get("links", [])]
        tp_u, fp_u, fn_u = _match_multiset(pred_links, exp_links)
        counts["links"]["tp"] += tp_u
        counts["links"]["fp"] += fp_u
        counts["links"]["fn"] += fn_u

        if collect_failures:
            case_errors: list[str] = []
            if fp > 0 or fn > 0:
                case_errors.append(
                    f"deadlines mismatch (expected={exp_deadlines}, predicted={pred_deadlines})"
                )
            if fp_e > 0 or fn_e > 0:
                case_errors.append(
                    f"event_dates mismatch (expected={exp_events}, predicted={pred_events})"
                )
            if fp_a > 0 or fn_a > 0:
                case_errors.append(
                    f"actions mismatch (expected={exp_actions}, predicted={pred_actions})"
                )
            if fp_d > 0 or fn_d > 0:
                case_errors.append(
                    f"documents mismatch (expected={exp_docs}, predicted={pred_docs})"
                )
            if fp_u > 0 or fn_u > 0:
                case_errors.append(
                    f"links mismatch (expected={exp_links}, predicted={pred_links})"
                )
            for sk in ("minimum_cgpa", "minimum_percentage", "active_backlogs_allowed"):
                if pred_elig.get(sk) != exp_elig.get(sk):
                    case_errors.append(
                        f"eligibility.{sk} mismatch (expected={exp_elig.get(sk)}, predicted={pred_elig.get(sk)})"
                    )
            for lk in ("graduation_batches", "eligible_branches", "eligible_semesters", "degree_requirements"):
                if sorted(map(_normalize_match_text, pred_elig.get(lk, []))) != sorted(
                    map(_normalize_match_text, exp_elig.get(lk, []))
                ):
                    case_errors.append(
                        f"eligibility.{lk} mismatch (expected={exp_elig.get(lk, [])}, predicted={pred_elig.get(lk, [])})"
                    )

            if case_errors and len(failure_examples) < 10:
                failure_examples.append(
                    {
                        "case_id": case_id,
                        "notice_text": notice_text,
                        "mismatches": case_errors,
                        "possible_cause": _infer_failure_cause(case_errors, notice_text),
                    }
                )

    n_cases = len(cases)
    field_metrics = {
        field: _compute_prf(vals["tp"], vals["fp"], vals["fn"])
        for field, vals in counts.items()
    }
    single_value_accuracy = {
        field: round(correct / max(n_cases, 1), 4)
        for field, correct in single_field_correct.items()
    }
    total_tp = sum(v["tp"] for v in counts.values())
    total_fp = sum(v["fp"] for v in counts.values())
    total_fn = sum(v["fn"] for v in counts.values())

    return {
        "overall_micro_metrics": _compute_prf(total_tp, total_fp, total_fn),
        "field_metrics": field_metrics,
        "single_value_exact_match_accuracy": single_value_accuracy,
        "failure_examples": failure_examples,
    }


def evaluate_extraction() -> dict[str, Any]:
    """Evaluate proposed hybrid NLP pipeline and keyword baseline on benchmark cases."""
    if not EXTRACTION_TEST_CASES_PATH.exists():
        raise FileNotFoundError(
            f"Extraction evaluation dataset not found: {EXTRACTION_TEST_CASES_PATH}"
        )

    cases: list[dict[str, Any]] = read_json(EXTRACTION_TEST_CASES_PATH)
    analyzer = NoticeAnalyzer()

    proposed_res = _score_extractor_cases(
        cases,
        lambda text, ref: analyzer.analyze(text, reference_date=ref),
        collect_failures=True,
    )
    baseline_res = _score_extractor_cases(
        cases,
        keyword_baseline_extract,
        collect_failures=False,
    )

    extraction_payload = {
        "total_evaluation_cases": len(cases),
        "matching_methodology": (
            "Strings are lowercased, whitespace-collapsed, and stripped of trailing punctuation. "
            "List items are matched one-to-one using normalized exact matching. "
            "Deadlines and event dates compare normalized (type, date, time) tuples. "
            "Required actions compare normalized (action, requirement_level) tuples. "
            "Single-value eligibility fields report exact-match accuracy across all notices "
            "as well as precision/recall/F1 over populated criteria."
        ),
        "overall_micro_metrics": proposed_res["overall_micro_metrics"],
        "field_metrics": proposed_res["field_metrics"],
        "single_value_exact_match_accuracy": proposed_res["single_value_exact_match_accuracy"],
        "baseline_comparison": {
            "Keyword-based baseline": {
                "overall": baseline_res["overall_micro_metrics"],
                "field_metrics": baseline_res["field_metrics"],
            },
            "Proposed hybrid approach": {
                "overall": proposed_res["overall_micro_metrics"],
                "field_metrics": proposed_res["field_metrics"],
            },
        },
        "failure_examples": proposed_res["failure_examples"],
    }
    write_json(extraction_payload, EXTRACTION_METRICS_PATH)
    return extraction_payload


def _infer_failure_cause(mismatches: list[str], notice_text: str) -> str:
    """Provide a concise diagnostic reason for observed extraction mismatches."""
    joined = " ".join(mismatches).lower()
    if "deadlines" in joined or "event_dates" in joined:
        if any(w in notice_text.lower() for w in ("week", "month", "tba", "shortly")):
            return "Vague or unresolvable temporal expression cannot be deterministically mapped to ISO YYYY-MM-DD."
        return "Multi-clause context or implicit temporal cue differed from keyword heuristics."
    if "actions" in joined:
        return "Rule-based verb phrase boundaries or dependency attachment differed slightly from exact gold wording."
    if "eligibility" in joined:
        return "Eligibility context cue or phrasing outside covered regex patterns."
    return "Pattern boundary or phrasing differed from normalized exact-match target."


def main() -> None:
    """Run both classification evaluation and information extraction benchmarking."""
    cls_metrics = evaluate_classification(seed=RANDOM_SEED)
    ext_metrics = evaluate_extraction()

    print("Classification evaluation saved to:", CLASSIFICATION_METRICS_PATH)
    print("Model comparison CSV saved to:", MODEL_COMPARISON_PATH)
    print("Confusion matrix saved to:", CONFUSION_MATRIX_PATH)
    print("\nTest Set Model Comparison:")
    for algo, res in cls_metrics["test_results"].items():
        print(
            f"  - {algo}: acc={res['accuracy']:.4f}, "
            f"macro_p={res['macro_precision']:.4f}, "
            f"macro_r={res['macro_recall']:.4f}, "
            f"macro_f1={res['macro_f1']:.4f}"
        )

    print("\nInformation Extraction Evaluation saved to:", EXTRACTION_METRICS_PATH)
    print(f"Evaluated {ext_metrics['total_evaluation_cases']} manual benchmark notices:")
    for field, vals in ext_metrics["field_metrics"].items():
        print(
            f"  - {field}: P={vals['precision']:.4f}, "
            f"R={vals['recall']:.4f}, F1={vals['f1_score']:.4f}"
        )
    print("\nBaseline vs Proposed Overall Extraction Comparison:")
    for approach_name, data in ext_metrics["baseline_comparison"].items():
        ov = data["overall"]
        print(
            f"  - {approach_name}: P={ov['precision']:.4f}, "
            f"R={ov['recall']:.4f}, F1={ov['f1_score']:.4f}"
        )

    # Also save concise evaluation_summary.md artifact
    summary_lines = [
        "# NoticeLens Evaluation Summary",
        "",
        f"- **Selected Classifier (validation macro F1):** {cls_metrics['selected_algorithm']}",
        f"- **Dataset Splits:** Train={cls_metrics['dataset_splits']['train_size']}, "
        f"Validation={cls_metrics['dataset_splits']['validation_size']}, "
        f"Test={cls_metrics['dataset_splits']['test_size']}",
        "",
        "## Classification Comparison (Held-Out Test Set)",
        "",
        "| Algorithm | Accuracy | Precision | Recall | F1-score |",
        "|---|---:|---:|---:|---:|",
    ]
    for algo, res in cls_metrics["test_results"].items():
        summary_lines.append(
            f"| {algo} | {res['accuracy']:.4f} | {res['macro_precision']:.4f} | "
            f"{res['macro_recall']:.4f} | {res['macro_f1']:.4f} |"
        )
    summary_lines.extend(
        [
            "",
            "## Information Extraction Comparison (64 Benchmark Notices)",
            "",
            "| Approach | Precision | Recall | F1-score |",
            "|---|---:|---:|---:|",
        ]
    )
    for app_name, data in ext_metrics["baseline_comparison"].items():
        ov = data["overall"]
        summary_lines.append(
            f"| {app_name} | {ov['precision']:.4f} | {ov['recall']:.4f} | {ov['f1_score']:.4f} |"
        )
    ensure_directory(EVALUATION_SUMMARY_PATH.parent)
    EVALUATION_SUMMARY_PATH.write_text("\n".join(summary_lines) + "\n", encoding=FILE_ENCODING)


if __name__ == "__main__":
    main()
