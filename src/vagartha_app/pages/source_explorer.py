"""Browse dataset records by their original source labels."""

import plotly.graph_objects as go
import streamlit as st

from vagartha_app.common import (
    cached_overview,
    cached_search,
    configure_page,
    dataset_identity,
    render_chart,
    render_header,
    render_records,
    render_source_filter,
)


def main() -> None:
    configure_page("Source Explorer")
    render_header(
        "Source Explorer",
        "Filter by the exact `source` labels stored in Vāgartha and inspect matching records.",
    )
    sources = render_source_filter("source-explorer")
    dataset_name, split = dataset_identity()
    report = cached_overview(dataset_name, split)
    counts = [
        item
        for item in report["source_counts"]
        if not sources or item["source"] in set(sources)
    ]

    chart = go.Figure(
        go.Bar(
            x=[item["records"] for item in reversed(counts[:20])],
            y=[item["source"] for item in reversed(counts[:20])],
            orientation="h",
            hovertemplate="%{y}<br>Records: %{x:,}<extra></extra>",
        )
    )
    chart.update_layout(title="Source record counts", xaxis_title="Records")
    render_chart(chart, "source-explorer-counts")

    with st.form("source-search-form"):
        query = st.text_input("Search in verse or explanation")
        fields = st.multiselect(
            "Search fields",
            options=["shloka", "explanation"],
            default=["shloka", "explanation"],
        )
        page_size = st.selectbox("Records per page", [10, 20, 50], index=1)
        submitted = st.form_submit_button("Find records")
    if submitted:
        st.session_state["source_query"] = query
        st.session_state["source_fields"] = tuple(fields)
        st.session_state["source_page_size"] = page_size
        st.session_state["source_page"] = 1

    active_query = st.session_state.get("source_query", "")
    active_fields = st.session_state.get(
        "source_fields",
        ("shloka", "explanation"),
    )
    active_page_size = st.session_state.get("source_page_size", 20)
    first_page = cached_search(
        dataset_name,
        split,
        active_query,
        sources,
        active_fields,
        active_page_size,
        0,
    )
    page_count = max(
        1,
        (first_page["total_matches"] + active_page_size - 1) // active_page_size,
    )
    page_number = st.number_input(
        "Page",
        min_value=1,
        max_value=page_count,
        value=min(st.session_state.get("source_page", 1), page_count),
        step=1,
        key="source_page",
    )
    st.caption(f"{first_page['total_matches']:,} matching records · page {page_number} of {page_count}")
    if page_number == 1:
        records = first_page["records"]
    else:
        records = cached_search(
            dataset_name,
            split,
            active_query,
            sources,
            active_fields,
            active_page_size,
            (page_number - 1) * active_page_size,
        )["records"]
    render_records(records)
