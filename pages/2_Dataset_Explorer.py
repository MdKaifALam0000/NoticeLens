"""Dataset Explorer page for NoticeLens."""

import pandas as pd
import streamlit as st

from src.config import CATEGORIES, FILE_ENCODING
from ui.charts import plot_category_distribution
from ui.components import render_sidebar_branding
from ui.session import load_model_metadata, load_raw_dataset
from ui.styles import inject_styles


def main() -> None:
    """Render dataset statistics, search, filtering, preview, and download."""
    st.set_page_config(
        page_title="Dataset Explorer – NoticeLens",
        page_icon="🗂️",
        layout="wide",
    )
    inject_styles()
    render_sidebar_branding()

    st.title("Academic Notices Dataset Explorer")
    st.caption(
        "Inspect the synthetic balanced academic notice dataset, partition counts, "
        "and anti-leakage template-group structure."
    )

    df = load_raw_dataset()
    if df is None or df.empty:
        st.error(
            "Dataset file `data/raw/academic_notices.csv` is missing or empty. "
            "Generate it using `python -m scripts.generate_dataset`."
        )
        return

    metadata = load_model_metadata()
    train_sz = metadata["training_dataset_size"] if metadata else "N/A"
    val_sz = metadata["validation_dataset_size"] if metadata else "N/A"
    test_sz = metadata["testing_dataset_size"] if metadata else "N/A"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Notices", len(df))
    m2.metric("Categories", df["category"].nunique())
    m3.metric("Source Type", ", ".join(df["source_type"].unique()))
    m4.metric("Train / Val / Test", f"{train_sz} / {val_sz} / {test_sz}")

    st.warning(
        "Synthetic Data Notice: This dataset was synthetically generated with 120 distinct "
        "template groups (20 per category) for academic evaluation. Synthetic performance "
        "does not automatically guarantee equivalent accuracy on uncurated real college notices."
    )

    with st.expander("Dataset Columns & Anti-Leakage Partitioning", expanded=False):
        st.write("**Columns:**", ", ".join(df.columns))
        st.write(
            "**Template-Group Separation:** Each category contains 20 independently worded "
            "`template_group` identifiers (`14` train, `3` validation, `3` test). No template group "
            "ever spans across partitions, preventing memorization of phrasing templates."
        )

    st.pyplot(plot_category_distribution(df))

    st.subheader("Browse & Filter Notices")
    f1, f2 = st.columns([1.2, 2.0])
    with f1:
        selected_cat = st.selectbox(
            "Filter by Category",
            options=["All"] + CATEGORIES,
        )
    with f2:
        search_query = st.text_input(
            "Search Notice Text or ID",
            placeholder="Type keyword (e.g., CGPA, Seminar Hall, Scholarship)...",
        )

    filtered = df
    if selected_cat != "All":
        filtered = filtered[filtered["category"] == selected_cat]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[
            filtered["notice_text"].str.lower().str.contains(q, regex=False)
            | filtered["notice_id"].str.lower().str.contains(q, regex=False)
        ]

    st.write(f"Showing first **{min(20, len(filtered))}** of **{len(filtered)}** matching notices:")
    st.dataframe(filtered.head(20), use_container_width=True, hide_index=True)

    if not filtered.empty:
        sample_ids = filtered.head(20)["notice_id"].tolist()
        chosen_id = st.selectbox("Preview Single Notice", options=sample_ids)
        row = filtered[filtered["notice_id"] == chosen_id].iloc[0]
        st.info(
            f"**{row['notice_id']}** | Category: **{row['category']}** | "
            f"Template Group: `{row['template_group']}` | Source: `{row['source_type']}`\n\n"
            f"{row['notice_text']}"
        )

    csv_payload = df.to_csv(index=False).encode(FILE_ENCODING)
    st.download_button(
        label="Download Full Dataset (academic_notices.csv)",
        data=csv_payload,
        file_name="academic_notices.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
