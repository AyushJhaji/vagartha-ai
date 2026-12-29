"""Integrated Vāgartha Literature Explorer and Knowledge Assistant."""

import streamlit as st

from vagartha_app.pages.comparative_literature import main as comparative_literature
from vagartha_app.pages.concept_explorer import main as concept_explorer
from vagartha_app.pages.knowledge_assistant import main as knowledge_assistant
from vagartha_app.pages.overview import main as overview
from vagartha_app.pages.semantic_clustering import main as semantic_clustering
from vagartha_app.pages.semantic_search import main as semantic_search
from vagartha_app.pages.source_explorer import main as source_explorer
from vagartha_app.pages.text_analytics import main as text_analytics


pages = {
    "Explore": [
        st.Page(
            overview,
            title="Overview Dashboard",
            url_path="overview-dashboard",
            icon="🏛️",
            default=True,
        ),
        st.Page(
            source_explorer,
            title="Source Explorer",
            url_path="source-explorer",
            icon="📚",
        ),
    ],
    "Analyze": [
        st.Page(
            text_analytics,
            title="Sanskrit Text Analytics",
            url_path="sanskrit-text-analytics",
            icon="🔤",
        ),
        st.Page(
            concept_explorer,
            title="Philosophical Concept Explorer",
            url_path="philosophical-concepts",
            icon="🪷",
        ),
        st.Page(
            semantic_clustering,
            title="Semantic Clustering",
            url_path="semantic-clustering",
            icon="🔎",
        ),
        st.Page(
            comparative_literature,
            title="Comparative Literature Explorer",
            url_path="comparative-literature",
            icon="⚖️",
        ),
    ],
    "Search & ask": [
        st.Page(
            semantic_search,
            title="Semantic Search",
            url_path="semantic-search",
            icon="🔍",
        ),
        st.Page(
            knowledge_assistant,
            title="Knowledge Assistant",
            url_path="knowledge-assistant",
            icon="💬",
        ),
    ],
}
st.navigation(pages).run()
