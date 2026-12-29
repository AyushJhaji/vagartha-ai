"""Sentence-embedding semantic clustering for sampled explanation records."""

import plotly.graph_objects as go
import streamlit as st

from analytics.explorer import EMBEDDING_MODEL, semantic_cluster
from vagartha_app.common import (
    cached_sample,
    configure_page,
    dataset_identity,
    render_chart,
    render_header,
    render_records,
    render_source_filter,
)


def main() -> None:
    configure_page("Semantic Clustering")
    render_header(
        "Semantic Clustering",
        "Group a bounded sample by sentence embeddings of the English explanations.",
    )
    st.warning(
        "Clusters are exploratory algorithm outputs, not dataset source categories or "
        "scholarly labels. The model analyzes `explanation`; Sanskrit verses remain "
        "available for inspecting each record."
    )
    st.caption(
        f"Model: `{EMBEDDING_MODEL}`. It downloads once on first use and runs locally."
    )
    sources = render_source_filter("semantic-clustering")
    with st.form("clustering-form"):
        sample_size = st.slider("Records to sample", 20, 500, 100, step=20)
        cluster_count = st.slider(
            "Number of clusters",
            2,
            min(12, sample_size),
            min(5, sample_size),
        )
        seed = st.number_input("Sampling and clustering seed", min_value=0, value=42)
        submitted = st.form_submit_button("Generate clusters")

    if submitted:
        dataset_name, split = dataset_identity()
        with st.spinner("Sampling records and creating local sentence embeddings..."):
            sample = cached_sample(
                dataset_name,
                split,
                sources,
                sample_size,
                int(seed),
            )
            try:
                st.session_state["semantic_cluster_result"] = semantic_cluster(
                    sample,
                    cluster_count,
                    text_field="explanation",
                )
            except (ValueError, ImportError) as error:
                st.error(f"Could not create clusters: {error}")
                return

    result = st.session_state.get("semantic_cluster_result")
    if not result:
        st.caption("Choose the sample and cluster count, then generate clusters.")
        return

    records = result["records"]
    figure = go.Figure()
    for cluster in result["clusters"]:
        points = [
            record for record in records if record["cluster"] == cluster["cluster"]
        ]
        figure.add_trace(
            go.Scatter(
                x=[record["x"] for record in points],
                y=[record["y"] for record in points],
                mode="markers",
                name=f"Cluster {cluster['cluster']}",
                marker={"size": 9, "opacity": 0.75},
                customdata=[
                    [
                        record["source"],
                        record["record_index"],
                        str(record["shloka"])[:200],
                    ]
                    for record in points
                ],
                hovertemplate=(
                    "Cluster %{fullData.name}<br>Source: %{customdata[0]}"
                    "<br>Record: %{customdata[1]}<br>%{customdata[2]}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title=f"Embedding clusters · {len(records)} records",
        xaxis_title="PCA component 1",
        yaxis_title="PCA component 2",
        legend_title="Numeric cluster IDs",
    )
    render_chart(figure, "semantic-cluster-map")
    st.dataframe(result["clusters"], width="stretch", hide_index=True)

    cluster_ids = [item["cluster"] for item in result["clusters"]]
    selected_cluster = st.selectbox("Inspect a cluster", ["All"] + cluster_ids)
    if selected_cluster == "All":
        visible_records = records
    else:
        visible_records = [
            record for record in records if record["cluster"] == selected_cluster
        ]
    render_records(visible_records[:30])
