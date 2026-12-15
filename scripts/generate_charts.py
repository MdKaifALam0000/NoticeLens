"""Generate publication-ready Matplotlib evaluation charts at >= 200 DPI."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BENCHMARK_RESULTS_PATH,
    CATEGORIES,
    CHARTS_DIR,
    CLASSIFICATION_METRICS_PATH,
    CONFUSION_MATRIX_PATH,
    EXTRACTION_METRICS_PATH,
    FILE_ENCODING,
    MODEL_COMPARISON_PATH,
    RAW_DATASET_PATH,
)
from src.utils import ensure_directory, read_json

DPI = 220

# Accessible academic indigo/blue/slate palette
PRIMARY_BLUE = "#1E40AF"
INDIGO = "#4338CA"
TEAL = "#0F766E"
AMBER = "#B45309"
SLATE = "#64748B"


def _apply_clean_style(ax: plt.Axes) -> None:
    """Apply consistent clean white-background academic styling."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5, color="#CBD5E1")
    ax.set_axisbelow(True)


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}") -> None:
    """Place legible numeric labels above bar containers."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0F172A",
            fontweight="semibold",
        )


def generate_category_distribution_chart(output_path: Path) -> None:
    """Plot category distribution from the raw synthetic academic notice dataset."""
    df = pd.read_csv(RAW_DATASET_PATH, encoding=FILE_ENCODING)
    counts = [int((df["category"] == cat).sum()) for cat in CATEGORIES]
    labels = [cat.replace("General Announcement", "General\nAnnouncement") for cat in CATEGORIES]

    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="white")
    _apply_clean_style(ax)
    bars = ax.bar(labels, counts, color=PRIMARY_BLUE, width=0.55)
    _annotate_bars(ax, bars, fmt="{:.0f}")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_xlabel("Notice Category", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Number of Notices", fontsize=10.5)
    ax.set_title(
        f"Dataset Category Distribution (Total = {len(df)} Synthetic Notices)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_model_accuracy_chart(output_path: Path) -> None:
    """Plot accuracy comparison across the three classification models."""
    comp_df = pd.read_csv(MODEL_COMPARISON_PATH, encoding=FILE_ENCODING)
    cls_metrics = read_json(CLASSIFICATION_METRICS_PATH)
    selected = cls_metrics.get("selected_algorithm", "")

    algos = comp_df["Algorithm"].tolist()
    accs = comp_df["Accuracy"].tolist()
    bar_colors = [INDIGO if algo == selected else SLATE for algo in algos]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    _apply_clean_style(ax)
    bars = ax.bar(algos, accs, color=bar_colors, width=0.48)
    _annotate_bars(ax, bars, fmt="{:.4f}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Classification Algorithm", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Held-Out Test Accuracy", fontsize=10.5)
    ax.set_title(
        "Model Accuracy Comparison on Held-Out Test Set (90 Notices)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_model_comparison_chart(output_path: Path) -> None:
    """Plot grouped Precision, Recall, and F1-score comparison across classifiers."""
    comp_df = pd.read_csv(MODEL_COMPARISON_PATH, encoding=FILE_ENCODING)
    algos = comp_df["Algorithm"].tolist()
    precision = comp_df["Precision"].tolist()
    recall = comp_df["Recall"].tolist()
    f1 = comp_df["F1-score"].tolist()

    x = np.arange(len(algos))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor="white")
    _apply_clean_style(ax)
    b1 = ax.bar(x - width, precision, width, label="Macro Precision", color=PRIMARY_BLUE)
    b2 = ax.bar(x, recall, width, label="Macro Recall", color=TEAL)
    b3 = ax.bar(x + width, f1, width, label="Macro F1-score", color=INDIGO)

    _annotate_bars(ax, b1, fmt="{:.2f}")
    _annotate_bars(ax, b2, fmt="{:.2f}")
    _annotate_bars(ax, b3, fmt="{:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Classification Algorithm", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Macro-Averaged Score", fontsize=10.5)
    ax.set_title(
        "Macro Precision, Recall & F1-Score Comparison (Held-Out Test Set)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_confusion_matrix_chart(output_path: Path) -> None:
    """Regenerate confusion matrix chart for the selected classifier."""
    cls_metrics = read_json(CLASSIFICATION_METRICS_PATH)
    selected = cls_metrics["selected_algorithm"]
    res = cls_metrics["test_results"][selected]
    cm = np.array(res["confusion_matrix"])
    labels = [cat.replace("General Announcement", "General\nAnnouncement") for cat in CATEGORIES]

    fig, ax = plt.subplots(figsize=(8.8, 6.8), facecolor="white")
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CATEGORIES)),
        yticks=np.arange(len(CATEGORIES)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Category",
        xlabel="Predicted Category",
        title=(
            f"Confusion Matrix – {selected}\n"
            f"Test Accuracy: {res['accuracy']:.2%} | Macro F1: {res['macro_f1']:.4f}"
        ),
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0F172A",
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_per_category_f1_chart(output_path: Path) -> None:
    """Plot per-category F1-scores for the selected classifier."""
    cls_metrics = read_json(CLASSIFICATION_METRICS_PATH)
    selected = cls_metrics["selected_algorithm"]
    per_cat = cls_metrics["test_results"][selected]["per_category"]

    labels = [cat.replace("General Announcement", "General\nAnnouncement") for cat in CATEGORIES]
    scores = [per_cat[cat]["f1_score"] for cat in CATEGORIES]

    fig, ax = plt.subplots(figsize=(8.8, 5.2), facecolor="white")
    _apply_clean_style(ax)
    bars = ax.bar(labels, scores, color=PRIMARY_BLUE, width=0.55)
    _annotate_bars(ax, bars, fmt="{:.3f}")
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Notice Category", fontsize=10.5, labelpad=8)
    ax.set_ylabel("F1-Score", fontsize=10.5)
    ax.set_title(
        f"Per-Category F1-Score ({selected}, Held-Out Test Set)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_extraction_performance_chart(output_path: Path) -> None:
    """Plot Precision, Recall, and F1-score for each information extraction field."""
    ext_metrics = read_json(EXTRACTION_METRICS_PATH)
    field_metrics = ext_metrics["field_metrics"]

    fields = list(field_metrics.keys())
    display_labels = [f.replace("_", "\n").title() for f in fields]
    precision = [field_metrics[f]["precision"] for f in fields]
    recall = [field_metrics[f]["recall"] for f in fields]
    f1 = [field_metrics[f]["f1_score"] for f in fields]

    x = np.arange(len(fields))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    _apply_clean_style(ax)
    b1 = ax.bar(x - width, precision, width, label="Precision", color=PRIMARY_BLUE)
    b2 = ax.bar(x, recall, width, label="Recall", color=TEAL)
    b3 = ax.bar(x + width, f1, width, label="F1-score", color=INDIGO)

    _annotate_bars(ax, b1, fmt="{:.2f}")
    _annotate_bars(ax, b2, fmt="{:.2f}")
    _annotate_bars(ax, b3, fmt="{:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Extracted Information Field", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Score", fontsize=10.5)
    ax.set_title(
        f"Hybrid Information Extraction Performance ({ext_metrics['total_evaluation_cases']} Benchmark Notices)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_baseline_comparison_chart(output_path: Path) -> None:
    """Plot keyword-based baseline vs proposed hybrid NLP extraction approach."""
    ext_metrics = read_json(EXTRACTION_METRICS_PATH)
    comp = ext_metrics["baseline_comparison"]
    base_fields = comp["Keyword-based baseline"]["field_metrics"]
    prop_fields = comp["Proposed hybrid approach"]["field_metrics"]

    fields = list(prop_fields.keys())
    display_labels = [f.replace("_", "\n").title() for f in fields] + ["Overall\nMicro"]
    base_f1 = [base_fields[f]["f1_score"] for f in fields] + [
        comp["Keyword-based baseline"]["overall"]["f1_score"]
    ]
    prop_f1 = [prop_fields[f]["f1_score"] for f in fields] + [
        comp["Proposed hybrid approach"]["overall"]["f1_score"]
    ]

    x = np.arange(len(display_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 5.5), facecolor="white")
    _apply_clean_style(ax)
    b1 = ax.bar(x - width / 2, base_f1, width, label="Keyword-Based Baseline", color=SLATE)
    b2 = ax.bar(x + width / 2, prop_f1, width, label="Proposed Hybrid NLP Approach", color=INDIGO)

    _annotate_bars(ax, b1, fmt="{:.2f}")
    _annotate_bars(ax, b2, fmt="{:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Evaluation Scope", fontsize=10.5, labelpad=8)
    ax.set_ylabel("F1-Score", fontsize=10.5)
    ax.set_title(
        "Information Extraction F1-Score: Keyword Baseline vs Proposed Hybrid Approach",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_processing_time_chart(output_path: Path) -> None:
    """Plot processing latency across short, medium, and long academic notices."""
    bench = read_json(BENCHMARK_RESULTS_PATH)
    tiers = ["short", "medium", "long"]
    tier_data = bench["latency_by_length_tier"]

    means = [tier_data[t]["mean_ms"] for t in tiers]
    medians = [tier_data[t]["median_ms"] for t in tiers]
    p95s = [tier_data[t]["p95_ms"] for t in tiers]
    labels = [f"{t.title()}\n(n={tier_data[t]['count']})" for t in tiers]

    x = np.arange(len(tiers))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.8, 5.2), facecolor="white")
    _apply_clean_style(ax)
    b1 = ax.bar(x - width, means, width, label="Mean (ms)", color=PRIMARY_BLUE)
    b2 = ax.bar(x, medians, width, label="Median (ms)", color=TEAL)
    b3 = ax.bar(x + width, p95s, width, label="95th Percentile (ms)", color=AMBER)

    _annotate_bars(ax, b1, fmt="{:.1f}")
    _annotate_bars(ax, b2, fmt="{:.1f}")
    _annotate_bars(ax, b3, fmt="{:.1f}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, max(p95s) * 1.22)
    ax.set_xlabel("Notice Length Tier", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Processing Time (ms)", fontsize=10.5)
    ax.set_title(
        f"End-to-End NLP Processing Latency ({bench['num_evaluated_notices']} Warmed-Up Notices)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def generate_all_charts() -> list[Path]:
    """Generate all required evaluation and benchmark charts."""
    ensure_directory(CHARTS_DIR)
    outputs = [
        CHARTS_DIR / "category_distribution.png",
        CHARTS_DIR / "model_accuracy.png",
        CHARTS_DIR / "model_comparison.png",
        CONFUSION_MATRIX_PATH,
        CHARTS_DIR / "per_category_f1.png",
        CHARTS_DIR / "extraction_performance.png",
        CHARTS_DIR / "baseline_comparison.png",
        CHARTS_DIR / "processing_time.png",
    ]
    generate_category_distribution_chart(outputs[0])
    generate_model_accuracy_chart(outputs[1])
    generate_model_comparison_chart(outputs[2])
    generate_confusion_matrix_chart(outputs[3])
    generate_per_category_f1_chart(outputs[4])
    generate_extraction_performance_chart(outputs[5])
    generate_baseline_comparison_chart(outputs[6])
    generate_processing_time_chart(outputs[7])
    return outputs


def main() -> None:
    """Generate all charts and list output paths."""
    paths = generate_all_charts()
    print(f"Generated {len(paths)} charts at >= {DPI} DPI:")
    for path in paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
