"""Compare records across exact source labels from the corpus."""

import plotly.graph_objects as go
import streamlit as st

from vagartha_app.common import (
    cached_comparison,
    cached_overview,
    cached_search,
    cached_sources,
    configure_page,
    dataset_identity,
    render_chart,
    render_header,
    render_records,
)


def main() -> None:
    configure_page("Comparative Literature Explorer")
    render_header(
        "Comparative Literature Explorer",
        "Compare corpus records using source labels exactly as stored in the dataset.",
    )
    dataset_name, split = dataset_identity()
    source_options = cached_sources(dataset_name, split)
    overview = cached_overview(dataset_name, split)
    defaults = [item["source"] for item in overview["source_counts"][:2]]
    selected = st.multiselect(
        "Choose sources to compare",
        options=source_options,
        default=defaults,
        help="Options are the dataset's exact source values; no category labels are inferred.",
    )
    if len(selected) < 2:
        st.info("Select at least two source labels to compare.")
        return

    summaries = cached_comparison(dataset_name, split, tuple(selected))
    counts, lengths = st.columns(2)
    with counts:
        chart = go.Figure(
            go.Bar(
                x=[item["records"] for item in summaries],
                y=[item["source"] for item in summaries],
                orientation="h",
                hovertemplate="%{y}<br>Records: %{x:,}<extra></extra>",
            )
        )
        chart.update_layout(title="Record counts", xaxis_title="Records")
        render_chart(chart, "comparative-source-counts")
    with lengths:
        chart = go.Figure()
        chart.add_trace(
            go.Bar(
                name="Mean verse length",
                x=[item["source"] for item in summaries],
                y=[item["mean_shloka_length"] for item in summaries],
            )
        )
        chart.add_trace(
            go.Bar(
                name="Mean explanation length",
                x=[item["source"] for item in summaries],
                y=[item["mean_explanation_length"] for item in summaries],
            )
        )
        chart.update_layout(
            title="Average text lengths",
            barmode="group",
            yaxis_title="Unicode code points",
        )
        render_chart(chart, "comparative-text-lengths")

    st.subheader("Most frequent Sanskrit tokens by source")
    token_chart = go.Figure()
    for summary in summaries:
        token_chart.add_trace(
            go.Bar(
                name=summary["source"],
                x=[item["token"] for item in summary["frequent_tokens"][:10]],
                y=[item["count"] for item in summary["frequent_tokens"][:10]],
                hovertemplate="%{x}<br>Occurrences: %{y:,}<extra></extra>",
            )
        )
    token_chart.update_layout(
        barmode="group",
        xaxis_title="Devanāgarī surface token",
        yaxis_title="Occurrences",
    )
    render_chart(token_chart, "comparative-sanskrit-tokens")

    st.subheader("Compare records")
    query = st.text_input("Optional phrase in Sanskrit verse or explanation")
    selected_sources = tuple(selected)
    results = cached_search(
        dataset_name,
        split,
        query,
        selected_sources,
        ("shloka", "explanation"),
        20,
        0,
    )
    st.caption(f"{results['total_matches']:,} matching records across selected sources.")
    render_records(results["records"])
