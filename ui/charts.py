"""Reusable Matplotlib figures rendered cleanly inside Streamlit pages."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CATEGORIES

PRIMARY_BLUE = "#1E40AF"
INDIGO = "#4338CA"
TEAL = "#0F766E"
SLATE = "#64748B"


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5, color="#CBD5E1")
    ax.set_axisbelow(True)


def _label_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}") -> None:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0F172A",
        )


def plot_accuracy_comparison(comp_df: pd.DataFrame, selected_algo: str) -> plt.Figure:
    """Create bar chart comparing classification accuracy."""
    algos = comp_df["Algorithm"].tolist()
    accs = comp_df["Accuracy"].tolist()
    colors = [INDIGO if a == selected_algo else SLATE for a in algos]

    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="white")
    _style_axes(ax)
    bars = ax.bar(algos, accs, color=colors, width=0.45)
    _label_bars(ax, bars, fmt="{:.4f}")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Classification Algorithm")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Model Accuracy Comparison (Held-Out Test Set)")
    fig.tight_layout()
    return fig


def plot_prf_comparison(comp_df: pd.DataFrame) -> plt.Figure:
    """Create grouped bar chart of Precision, Recall, and F1-score."""
    algos = comp_df["Algorithm"].tolist()
    x = np.arange(len(algos))
    width = 0.24

    fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor="white")
    _style_axes(ax)
    b1 = ax.bar(x - width, comp_df["Precision"], width, label="Macro Precision", color=PRIMARY_BLUE)
    b2 = ax.bar(x, comp_df["Recall"], width, label="Macro Recall", color=TEAL)
    b3 = ax.bar(x + width, comp_df["F1-score"], width, label="Macro F1-score", color=INDIGO)

    _label_bars(ax, b1, fmt="{:.2f}")
    _label_bars(ax, b2, fmt="{:.2f}")
    _label_bars(ax, b3, fmt="{:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(algos)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Classification Algorithm")
    ax.set_ylabel("Macro Score")
    ax.set_title("Precision, Recall & F1-Score Comparison")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm_matrix: list[list[int]], selected_algo: str) -> plt.Figure:
    """Render confusion matrix heatmap with counts and axis labels."""
    cm = np.array(cm_matrix)
    labels = [c.replace("General Announcement", "General\nAnnouncement") for c in CATEGORIES]

    fig, ax = plt.subplots(figsize=(7.6, 5.8), facecolor="white")
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CATEGORIES)),
        yticks=np.arange(len(CATEGORIES)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Category",
        ylabel="Actual Category",
        title=f"Confusion Matrix – {selected_algo}",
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
                fontweight="bold",
            )
    fig.tight_layout()
    return fig


def plot_category_distribution(df: pd.DataFrame) -> plt.Figure:
    """Create category distribution bar chart for the Dataset Explorer page."""
    counts = [int((df["category"] == cat).sum()) for cat in CATEGORIES]
    labels = [cat.replace("General Announcement", "General\nAnnouncement") for cat in CATEGORIES]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor="white")
    _style_axes(ax)
    bars = ax.bar(labels, counts, color=PRIMARY_BLUE, width=0.52)
    _label_bars(ax, bars, fmt="{:.0f}")
    ax.set_ylim(0, max(counts) * 1.18 if counts else 10)
    ax.set_xlabel("Notice Category")
    ax.set_ylabel("Number of Notices")
    ax.set_title(f"Category Distribution ({len(df)} Notices)")
    fig.tight_layout()
    return fig


def plot_extraction_baseline_comparison(ext_metrics: dict[str, Any]) -> plt.Figure:
    """Create F1-score comparison chart between baseline and proposed IE."""
    comp = ext_metrics["baseline_comparison"]
    base_fields = comp["Keyword-based baseline"]["field_metrics"]
    prop_fields = comp["Proposed hybrid approach"]["field_metrics"]
    fields = list(prop_fields.keys())
    labels = [f.replace("_", "\n").title() for f in fields] + ["Overall\nMicro"]
    base_vals = [base_fields[f]["f1_score"] for f in fields] + [
        comp["Keyword-based baseline"]["overall"]["f1_score"]
    ]
    prop_vals = [prop_fields[f]["f1_score"] for f in fields] + [
        comp["Proposed hybrid approach"]["overall"]["f1_score"]
    ]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor="white")
    _style_axes(ax)
    b1 = ax.bar(x - width / 2, base_vals, width, label="Keyword Baseline", color=SLATE)
    b2 = ax.bar(x + width / 2, prop_vals, width, label="Proposed Hybrid NLP", color=INDIGO)
    _label_bars(ax, b1, fmt="{:.2f}")
    _label_bars(ax, b2, fmt="{:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-Score")
    ax.set_title("Keyword Baseline vs Proposed Hybrid Approach (F1-Score)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    return fig
