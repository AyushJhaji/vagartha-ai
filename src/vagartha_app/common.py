"""Shared Streamlit utilities; all dataset analysis stays in analytics modules."""

import html
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from analytics.eda import analyze_dataset
from analytics.explorer import (
    compare_sources,
    explore_terms,
    get_sources,
    sample_records,
    search_records,
    search_sanskrit_token,
    token_frequencies,
)
from rag.index import (
    SemanticSearchIndex,
    dataset_fingerprint,
    index_directory,
    load_semantic_index,
)
from vagartha_ai.config import load_config, resolve_project_path
from vagartha_ai.data_loader import load_vagartha


FONT_FAMILY = "Nirmala UI, Noto Sans Devanagari, sans-serif"


@st.cache_data(show_spinner=False)
def dataset_settings() -> dict[str, Any]:
    return load_config().get("dataset", {})


@st.cache_resource(show_spinner="Loading the Vāgartha dataset...")
def _load_dataset(dataset_name: str, split: str, cache_dir: str | None):
    return load_vagartha(dataset_name, split, cache_dir)


def get_dataset():
    settings = dataset_settings()
    return _load_dataset(
        settings.get("name", "sarvamai/vagartha"),
        settings.get("split", "train"),
        settings.get("cache_dir"),
    )


def configured_semantic_index_path() -> tuple[Path, str, str]:
    config = load_config()
    dataset_name, split = dataset_identity()
    rag_settings = config.get("rag", {})
    model_name = rag_settings.get(
        "embedding_model",
        "intfloat/multilingual-e5-small",
    )
    fingerprint = dataset_fingerprint(get_dataset(), dataset_name, split)
    root = resolve_project_path(
        rag_settings.get("index_dir", "data/semantic_search")
    )
    return index_directory(root, model_name, fingerprint), model_name, fingerprint


@st.cache_resource(show_spinner="Verifying the saved semantic-search index...")
def cached_semantic_index(
    artifact_dir: str,
    model_name: str,
    fingerprint: str,
) -> SemanticSearchIndex:
    return load_semantic_index(
        artifact_dir,
        expected_model=model_name,
        expected_dataset_fingerprint=fingerprint,
    )


@st.cache_data(show_spinner="Calculating dataset overview...")
def cached_overview(dataset_name: str, split: str):
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return analyze_dataset(dataset, token_limit=50)


@st.cache_data(show_spinner=False)
def cached_sources(dataset_name: str, split: str) -> list[str]:
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return get_sources(dataset)


@st.cache_data(show_spinner=False)
def cached_search(
    dataset_name: str,
    split: str,
    query: str,
    sources: tuple[str, ...],
    fields: tuple[str, ...],
    limit: int,
    offset: int,
):
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return search_records(dataset, query, sources, fields, limit, offset)


@st.cache_data(show_spinner=False)
def cached_tokens(
    dataset_name: str,
    split: str,
    sources: tuple[str, ...],
    limit: int,
):
    if not sources:
        return cached_overview(dataset_name, split)["frequent_tokens"][:limit]
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return token_frequencies(dataset, sources or None, limit)


@st.cache_data(show_spinner=False)
def cached_token_search(
    dataset_name: str,
    split: str,
    token: str,
    sources: tuple[str, ...],
    limit: int,
):
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return search_sanskrit_token(dataset, token, sources or None, limit)


@st.cache_data(show_spinner=False)
def cached_concepts(
    dataset_name: str,
    split: str,
    terms: tuple[str, ...],
    sources: tuple[str, ...],
    record_limit: int,
):
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return explore_terms(dataset, terms, sources or None, record_limit)


@st.cache_data(show_spinner=False)
def cached_comparison(
    dataset_name: str,
    split: str,
    sources: tuple[str, ...],
):
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return compare_sources(dataset, sources)


@st.cache_data(show_spinner=False)
def cached_sample(
    dataset_name: str,
    split: str,
    sources: tuple[str, ...],
    sample_size: int,
    seed: int,
):
    settings = dataset_settings()
    dataset = _load_dataset(dataset_name, split, settings.get("cache_dir"))
    return sample_records(dataset, sources or None, sample_size, seed)


def configure_page(title: str) -> None:
    st.set_page_config(page_title=f"{title} · Vāgartha", page_icon="🪷", layout="wide")
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"], [data-testid="stMarkdownContainer"] {{
            font-family: {FONT_FAMILY};
        }}
        .sanskrit-text {{
            font-family: {FONT_FAMILY};
            font-size: 1.35rem;
            line-height: 1.9;
            direction: ltr;
            unicode-bidi: plaintext;
            overflow-wrap: anywhere;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def dataset_identity() -> tuple[str, str]:
    settings = dataset_settings()
    return (
        settings.get("name", "sarvamai/vagartha"),
        settings.get("split", "train"),
    )


def render_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def render_source_filter(key: str) -> tuple[str, ...]:
    dataset_name, split = dataset_identity()
    choices = cached_sources(dataset_name, split)
    selected = st.sidebar.multiselect(
        "Filter by source",
        options=choices,
        key=f"{key}_source_filter",
        help="These options are the exact labels stored in the dataset's source column.",
    )
    if not selected:
        st.sidebar.caption("No source selected: showing all sources.")
    return tuple(selected)


def render_records(records: list[dict[str, Any]]) -> None:
    if not records:
        st.info("No matching records.")
        return

    for record in records:
        record_index = record.get("record_id", record.get("record_index", "?"))
        source = str(record.get("source") or "(missing source)")
        record_label = (
            f"Record ID {record_index}"
            if "record_id" in record
            else f"Record {record_index}"
        )
        with st.expander(f"{record_label} · {source}"):
            if record.get("similarity") is not None:
                st.metric("Cosine similarity", f"{record['similarity']:.4f}")
                if record.get("matched_field"):
                    st.caption(
                        f"Best match: {record['matched_field']} "
                        f"chunk {record.get('matched_chunk', 0)}"
                    )
            shloka = html.escape(str(record.get("shloka") or ""))
            st.markdown(
                f'<div lang="sa" class="sanskrit-text">{shloka}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("**Explanation**")
            st.markdown(str(record.get("explanation") or "_No explanation._"))
            if record.get("matched_terms"):
                st.caption("Matched terms: " + ", ".join(record["matched_terms"]))
            if record.get("cluster") is not None:
                st.caption(f"Exploratory cluster ID: {record['cluster']}")


def render_chart(figure: go.Figure, key: str) -> None:
    figure.update_layout(
        template="plotly_white",
        font={"family": FONT_FAMILY},
        margin={"l": 25, "r": 20, "t": 55, "b": 35},
    )
    st.plotly_chart(figure, width="stretch", key=key)


def result_pagination(total: int, key: str, page_size: int = 20) -> int:
    pages = max(1, (total + page_size - 1) // page_size)
    page_number = st.number_input(
        "Page",
        min_value=1,
        max_value=pages,
        value=1,
        step=1,
        key=f"{key}_page",
    )
    st.caption(f"{total:,} matching records · page {page_number} of {pages}")
    return (page_number - 1) * page_size
