"""Overview dashboard page."""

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
    configure_page("Overview Dashboard")
    render_header(
        "वागर्थ · Vāgartha",
        "Explore Sanskrit verses and their English explanations in the source dataset.",
    )
    sources = render_source_filter("overview")
    dataset_name, split = dataset_identity()
    report = cached_overview(dataset_name, split)

    selected_sources = set(sources)
    visible_sources = [
        item
        for item in report["source_counts"]
        if not selected_sources or item["source"] in selected_sources
    ]
    visible_total = sum(item["records"] for item in visible_sources)
    missing_count = sum(
        values["null"] + values["blank"]
        for values in report["missing_values"].values()
    )
    first, second, third, fourth = st.columns(4)
    first.metric("Records", f"{visible_total:,}")
    second.metric(
        "Sources",
        f"{len(visible_sources):,}" if selected_sources else f"{report['unique_sources']:,}",
    )
    third.metric("Missing values", f"{missing_count:,}")
    fourth.metric("Exact duplicate rows", f"{report['duplicate_records']:,}")

    top_sources = visible_sources[:15]
    source_figure = go.Figure(
        go.Bar(
            x=[item["records"] for item in reversed(top_sources)],
            y=[item["source"] for item in reversed(top_sources)],
            orientation="h",
            hovertemplate="%{y}<br>Records: %{x:,}<extra></extra>",
        )
    )
    source_figure.update_layout(title="Most represented source labels", xaxis_title="Records")
    render_chart(source_figure, "overview-source-counts")

    left, right = st.columns(2)
    with left:
        for key, title in (
            ("shloka_length", "Sanskrit verse length"),
            ("explanation_length", "Explanation length"),
        ):
            histogram = report[key]["histogram"]
            figure = go.Figure(
                go.Bar(
                    x=[(item["start"] + item["end"]) / 2 for item in histogram],
                    y=[item["count"] for item in histogram],
                    width=[item["end"] - item["start"] for item in histogram],
                    hovertemplate="Length midpoint: %{x:.0f}<br>Records: %{y:,}<extra></extra>",
                )
            )
            figure.update_layout(
                title=title,
                xaxis_title="Length (Unicode code points)",
                yaxis_title="Records",
            )
            render_chart(figure, f"overview-{key}")

    with right:
        st.subheader("Frequent Sanskrit tokens")
        for item in report["frequent_tokens"][:15]:
            st.write(f"**{item['token']}** — {item['count']:,}")
        st.caption("Surface forms from `shloka`; no stemming or lemmatization.")

    st.subheader("Record explorer")
    with st.form("overview-search-form"):
        query = st.text_input("Search Sanskrit verses or explanations")
        submitted = st.form_submit_button("Search records")
    if submitted:
        st.session_state["overview_query"] = query
    active_query = st.session_state.get("overview_query", "")
    results = cached_search(
        dataset_name,
        split,
        active_query,
        sources,
        ("shloka", "explanation"),
        10,
        0,
    )
    if active_query:
        st.caption(f"Showing up to 10 matches for {active_query!r}.")
    render_records(results["records"])
