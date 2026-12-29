"""Explore user-entered philosophical terms without fabricating concept labels."""

import plotly.graph_objects as go
import streamlit as st

from vagartha_app.common import (
    cached_concepts,
    configure_page,
    dataset_identity,
    render_chart,
    render_header,
    render_records,
    render_source_filter,
)


def main() -> None:
    configure_page("Philosophical Concept Explorer")
    render_header(
        "Philosophical Concept Explorer",
        "Search terms in the corpus text; Vāgartha does not provide concept annotations.",
    )
    st.info(
        "Enter the concepts or phrases you want to explore. Results are literal text "
        "matches in `shloka` and `explanation`, not verified philosophical classifications."
    )
    sources = render_source_filter("concept-explorer")
    with st.form("concept-search-form"):
        raw_terms = st.text_area(
            "Terms or phrases (comma- or line-separated)",
            placeholder="dharma, आत्मन्, moksha",
            height=100,
        )
        record_limit = st.slider("Example records to display", 10, 100, 30)
        submitted = st.form_submit_button("Explore terms")
    if submitted:
        terms = tuple(
            term.strip()
            for term in raw_terms.replace("\n", ",").split(",")
            if term.strip()
        )
        st.session_state["concept_terms"] = terms
        st.session_state["concept_record_limit"] = record_limit

    terms = st.session_state.get("concept_terms", ())
    if not terms:
        st.caption("Add at least one term or phrase to begin.")
        return

    dataset_name, split = dataset_identity()
    try:
        results = cached_concepts(
            dataset_name,
            split,
            terms,
            sources,
            st.session_state.get("concept_record_limit", 30),
        )
    except ValueError as error:
        st.warning(str(error))
        return

    chart = go.Figure(
        go.Bar(
            x=[item["matching_records"] for item in results["terms"]],
            y=[item["term"] for item in results["terms"]],
            orientation="h",
            hovertemplate="%{y}<br>Matching records: %{x:,}<extra></extra>",
        )
    )
    chart.update_layout(
        title="Literal phrase matches",
        xaxis_title="Matching records",
        yaxis={"autorange": "reversed"},
    )
    render_chart(chart, "philosophical-term-matches")

    for item in results["terms"]:
        with st.expander(f"{item['term']} · {item['matching_records']:,} records"):
            if item["source_counts"]:
                st.dataframe(item["source_counts"], width="stretch", hide_index=True)
            else:
                st.caption("No matching source records.")

    st.subheader("Matching records")
    st.caption(
        f"Showing at most {results['record_limit']} matching records across the submitted terms."
    )
    render_records(results["records"])
