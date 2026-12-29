"""Cross-lingual semantic retrieval over the saved Vāgartha index."""

import streamlit as st

from vagartha_app.common import (
    cached_semantic_index,
    configure_page,
    configured_semantic_index_path,
    render_header,
    render_records,
)


def main() -> None:
    configure_page("Semantic Search")
    render_header(
        "Semantic Search",
        "Find related Vāgartha verses with English or Sanskrit queries.",
    )
    st.caption(
        "Verses and explanations are embedded separately. Sanskrit semantic "
        "matching is exploratory; the reviewed evaluation set includes exact and "
        "near-exact Sanskrit lookups."
    )

    artifact_dir, model_name, fingerprint = configured_semantic_index_path()
    if not artifact_dir.exists():
        st.warning(
            "The saved semantic index is not built for the configured dataset and "
            "model. Build it once from the project root with "
            "`python -m rag.cli`; Streamlit will then reuse the saved files."
        )
        return
    try:
        index = cached_semantic_index(
            str(artifact_dir),
            model_name,
            fingerprint,
        )
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not load the saved semantic index: {error}")
        return

    st.caption(
        f"Model: `{index.model_name}` · {index.record_count:,} records · "
        f"{index.vector_count:,} indexed text chunks"
    )
    with st.form("semantic-search-form"):
        query = st.text_area(
            "English or Sanskrit query",
            placeholder="For example: How does self-control lead to knowledge?",
            height=100,
        )
        selected_sources = st.multiselect(
            "Filter by exact source label",
            options=index.sources,
            help="Source names are the original values stored in the dataset.",
        )
        submitted = st.form_submit_button("Search top five verses")
    if submitted:
        st.session_state["semantic_search_query"] = query
        st.session_state["semantic_search_sources"] = tuple(selected_sources)

    active_query = st.session_state.get("semantic_search_query", "")
    active_sources = st.session_state.get("semantic_search_sources", ())
    if active_query:
        try:
            with st.spinner("Searching the saved FAISS index..."):
                results = index.search(active_query, active_sources, top_k=5)
        except (RuntimeError, ValueError) as error:
            st.error(f"Semantic search failed: {error}")
        else:
            st.subheader("Top five matching verses")
            st.caption(
                "Scores are cosine similarity between normalized embeddings; "
                "the highest matching verse or explanation chunk determines each score."
            )
            render_records(results)

    st.subheader("Similar verse recommendations")
    with st.form("similar-verse-form"):
        record_id = st.number_input(
            "Record ID",
            min_value=0,
            max_value=index.record_count - 1,
            value=0,
            step=1,
        )
        recommend = st.form_submit_button("Recommend similar verses")
    if recommend:
        try:
            results = index.recommend_similar(
                int(record_id),
                active_sources,
                top_k=5,
            )
        except (RuntimeError, ValueError) as error:
            st.error(f"Could not recommend similar verses: {error}")
        else:
            st.caption(f"Closest verses to record {int(record_id)}.")
            render_records(results)
