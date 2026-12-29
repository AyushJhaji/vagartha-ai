"""Sanskrit token exploration and exact token search."""

import plotly.graph_objects as go
import streamlit as st

from vagartha_app.common import (
    cached_token_search,
    cached_tokens,
    configure_page,
    dataset_identity,
    render_chart,
    render_header,
    render_records,
    render_source_filter,
)


def main() -> None:
    configure_page("Sanskrit Text Analytics")
    render_header(
        "Sanskrit Text Analytics",
        "Explore Devanāgarī surface-token frequencies from `shloka` and find exact token matches.",
    )
    sources = render_source_filter("text-analytics")
    dataset_name, split = dataset_identity()
    limit = st.slider("Tokens to show", min_value=10, max_value=50, value=25)
    frequencies = cached_tokens(dataset_name, split, sources, limit)

    chart = go.Figure(
        go.Bar(
            x=[item["count"] for item in reversed(frequencies)],
            y=[item["token"] for item in reversed(frequencies)],
            orientation="h",
            hovertemplate="%{y}<br>Occurrences: %{x:,}<extra></extra>",
        )
    )
    chart.update_layout(title="Most frequent Sanskrit tokens", xaxis_title="Occurrences")
    render_chart(chart, "sanskrit-token-frequencies")
    st.caption(
        "Tokens are NFC-normalized Devanāgarī letter runs. "
        "Counts are surface forms, not lemmatized Sanskrit analyses."
    )

    with st.form("token-search-form"):
        token = st.text_input("Find an exact Devanāgarī token")
        submitted = st.form_submit_button("Search token")
    if submitted:
        st.session_state["exact_token_query"] = token
    active_token = st.session_state.get("exact_token_query", "")
    if active_token:
        try:
            results = cached_token_search(
                dataset_name,
                split,
                active_token,
                sources,
                50,
            )
        except ValueError as error:
            st.warning(str(error))
        else:
            st.subheader(f"Records containing {active_token}")
            st.caption(f"{results['total_matches']:,} exact-token matches.")
            render_records(results["records"])
