"""Model Evaluation & Benchmarking page for NoticeLens."""

import pandas as pd
import streamlit as st

from ui.charts import (
    plot_accuracy_comparison,
    plot_confusion_matrix,
    plot_extraction_baseline_comparison,
    plot_prf_comparison,
)
from ui.components import render_sidebar_branding
from ui.session import (
    load_benchmark_results,
    load_classification_metrics,
    load_extraction_metrics,
    load_model_comparison_df,
    load_model_metadata,
)
from ui.styles import inject_styles


def main() -> None:
    """Render classification, extraction, baseline, and latency evaluation results."""
    st.set_page_config(
        page_title="Model Evaluation – NoticeLens",
        page_icon="📊",
        layout="wide",
    )
    inject_styles()
    render_sidebar_branding()

    st.title("Model Evaluation & NLP Benchmarking")
    st.caption(
        "Empirical results computed directly from held-out synthetic test notices, "
        "64 manually annotated extraction notices, and runtime benchmarking."
    )

    cls_metrics = load_classification_metrics()
    ext_metrics = load_extraction_metrics()
    comp_df = load_model_comparison_df()
    metadata = load_model_metadata()
    bench = load_benchmark_results()

    if cls_metrics is None or comp_df is None or metadata is None:
        st.error(
            "Classification evaluation files are missing in results/ or models/. "
            "Run `python -m scripts.train_model` and `python -m scripts.evaluate_model` first."
        )
        return

    splits = cls_metrics["dataset_splits"]
    total_size = splits["train_size"] + splits["validation_size"] + splits["test_size"]
    selected_algo = cls_metrics["selected_algorithm"]

    # 10.1 Evaluation Overview
    st.subheader("Evaluation Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Notices", total_size)
    c2.metric("Train / Val / Test", f"{splits['train_size']} / {splits['validation_size']} / {splits['test_size']}")
    c3.metric("Categories", len(cls_metrics["categories"]))
    c4.metric("Selected Model", selected_algo)
    c5.metric("Selection Criterion", "Validation Macro F1")

    st.info(
        "Dataset Notice: All classification notices are synthetic and partitioned with "
        "template-group isolation (zero shared templates across train/validation/test). "
        "Model selection was performed strictly on the validation set (`macro F1`) before evaluating on the test set."
    )

    # 10.2 Model Comparison Table
    st.subheader("Classifier Comparison on Held-Out Test Set")
    display_comp = comp_df.rename(
        columns={
            "Precision": "Macro Precision",
            "Recall": "Macro Recall",
            "F1-score": "Macro F1",
        }
    ).copy()
    display_comp["Selected (Validation)"] = display_comp["Algorithm"].apply(
        lambda algo: "Selected" if algo == selected_algo else ""
    )
    st.dataframe(display_comp, use_container_width=True, hide_index=True)

    # 10.3 & 10.4 Accuracy & PRF Graphs
    col_acc, col_prf = st.columns(2)
    with col_acc:
        st.pyplot(plot_accuracy_comparison(comp_df, selected_algo))
    with col_prf:
        st.pyplot(plot_prf_comparison(comp_df))

    # 10.5 & 10.6 Confusion Matrix & Per-Category Performance
    selected_test = cls_metrics["test_results"][selected_algo]
    col_cm, col_percat = st.columns([1.15, 1.0])
    with col_cm:
        st.subheader(f"Confusion Matrix ({selected_algo})")
        st.pyplot(plot_confusion_matrix(selected_test["confusion_matrix"], selected_algo))
        st.caption(
            "Diagonal cells represent correctly classified notices; off-diagonal entries "
            "show misclassifications between categories."
        )

    with col_percat:
        st.subheader(f"Per-Category Performance ({selected_algo})")
        per_cat_rows = [
            {
                "Category": cat,
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1-score": vals["f1_score"],
                "Support": vals["support"],
            }
            for cat, vals in selected_test["per_category"].items()
        ]
        st.dataframe(pd.DataFrame(per_cat_rows), use_container_width=True, hide_index=True)
        st.caption(cls_metrics.get("generalization_note", ""))

    # 10.7 Information Extraction Evaluation & Section 11 Baseline Comparison
    st.divider()
    st.subheader("Information Extraction Evaluation")
    if ext_metrics is None:
        st.warning(
            "Information extraction metrics (`results/extraction_metrics.json`) were not found. "
            "Run `python -m scripts.evaluate_model`."
        )
    else:
        st.write(
            f"Evaluated on **{ext_metrics['total_evaluation_cases']}** manually annotated notices "
            "authored independently of classifier training templates."
        )
        field_rows = [
            {
                "Field": field.replace("_", " ").title(),
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1-score": vals["f1_score"],
                "TP": vals["true_positives"],
                "FP": vals["false_positives"],
                "FN": vals["false_negatives"],
            }
            for field, vals in ext_metrics["field_metrics"].items()
        ]
        col_ie_tbl, col_ie_single = st.columns([1.8, 1.0])
        with col_ie_tbl:
            st.dataframe(pd.DataFrame(field_rows), use_container_width=True, hide_index=True)
        with col_ie_single:
            st.markdown("**Single-Value Exact-Match Accuracy**")
            single_acc = ext_metrics.get("single_value_exact_match_accuracy", {})
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Eligibility Field": k, "Exact Accuracy": v}
                        for k, v in single_acc.items()
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.info(
            "**Why Classification Accuracy Differs from Extraction Metrics:** "
            "Classification assigns a single document-level category label (`Accuracy` and `Macro F1`), "
            "whereas information extraction recovers structured spans and normalized attributes (`Precision`, "
            "`Recall`, and `F1-score` over individual extracted items across multiple fields per notice)."
        )

        # Baseline vs Proposed Comparison
        if "baseline_comparison" in ext_metrics:
            st.subheader("Keyword-Based Baseline vs Proposed Hybrid NLP Approach")
            comp = ext_metrics["baseline_comparison"]
            base_rows = [
                {
                    "Approach": name,
                    "Precision": vals["overall"]["precision"],
                    "Recall": vals["overall"]["recall"],
                    "F1-score": vals["overall"]["f1_score"],
                }
                for name, vals in comp.items()
            ]
            st.dataframe(pd.DataFrame(base_rows), use_container_width=True, hide_index=True)
            st.pyplot(plot_extraction_baseline_comparison(ext_metrics))

        # Representative Failure Cases
        failures = ext_metrics.get("failure_examples", [])
        if failures:
            with st.expander("Representative Extraction Failure Cases", expanded=False):
                for item in failures[:6]:
                    st.markdown(f"**{item['case_id']}:** {item['notice_text']}")
                    st.caption(f"Mismatches: {'; '.join(item['mismatches'])}")
                    st.caption(f"Cause: {item['possible_cause']}")

    # Processing Time Benchmark Summary
    if bench is not None:
        st.divider()
        st.subheader("Inference Performance Benchmark")
        ov = bench["overall_latency"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Evaluated Notices", bench["num_evaluated_notices"])
        b2.metric("Mean Latency", f"{ov['mean_ms']:.2f} ms")
        b3.metric("Median Latency", f"{ov['median_ms']:.2f} ms")
        b4.metric("95th Percentile", f"{ov['p95_ms']:.2f} ms")

    # 10.8 Metric Explanations for Viva
    st.divider()
    st.subheader("Evaluation Metric Definitions (Viva Reference)")
    st.markdown(
        """
- **Accuracy:** Correct predictions divided by total predictions across all notices.
- **Precision:** Correct positive predictions divided by all predicted positives (`TP / (TP + FP)`).
- **Recall:** Correct positive predictions divided by all actual positives (`TP / (TP + FN)`).
- **F1-score:** Harmonic mean of precision and recall (`2 * P * R / (P + R)`).
- **Macro Averaging:** Computes the metric independently for each of the six categories and takes an unweighted mean, ensuring rare or harder categories like *General Announcement* carry equal weight.
        """
    )


if __name__ == "__main__":
    main()
