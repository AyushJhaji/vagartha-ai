"""Streamlit chat interface for evidence-grounded Vāgartha answers."""

import html
from typing import Any

import streamlit as st

from rag.assistant import (
    LLMConfigurationError,
    LLMError,
    LLMSettings,
    OpenAICompatibleClient,
    RAGAssistant,
)
from rag.index import SemanticSearchIndex
from vagartha_ai.config import load_config
from vagartha_app.common import (
    cached_semantic_index,
    configure_page,
    configured_semantic_index_path,
    render_header,
)


def _render_record(record: dict[str, Any]) -> None:
    record_id = int(record["record_id"])
    source = str(record["source"])
    with st.expander(f"Record ID {record_id} · {source}"):
        st.caption(
            f"Verified dataset metadata · Record ID {record_id} · "
            f"Source: {source} · Similarity: {record['similarity']:.4f}"
        )
        verse = html.escape(str(record["shloka"]))
        st.markdown("**Supporting Sanskrit verse**")
        st.markdown(
            f'<div lang="sa" class="sanskrit-text">{verse}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Original dataset explanation (verbatim)**")
        st.text(str(record["explanation"]))


def _render_assistant_message(message: dict[str, Any]) -> None:
    with st.chat_message("assistant"):
        if message.get("insufficient_evidence"):
            st.warning(message["content"])
            candidates = message.get("candidates", [])
            if candidates:
                st.caption(
                    "These low-similarity records were not used to generate an answer."
                )
                with st.expander("Low-similarity candidates"):
                    for record in candidates:
                        _render_record(record)
            return

        st.markdown("**AI-generated interpretation**")
        st.markdown(message["content"])
        records = message.get("records", [])
        if records:
            st.markdown("**Retrieved supporting verses and original explanations**")
            for record in records:
                _render_record(record)


def _load_index() -> tuple[SemanticSearchIndex | None, str | None]:
    artifact_dir, model_name, fingerprint = configured_semantic_index_path()
    if not artifact_dir.exists():
        return None, None
    try:
        return (
            cached_semantic_index(
                str(artifact_dir),
                model_name,
                fingerprint,
            ),
            None,
        )
    except (OSError, RuntimeError, ValueError) as error:
        return None, str(error)


def main() -> None:
    configure_page("Knowledge Assistant")
    render_header(
        "Vāgartha Sanskrit Knowledge Assistant",
        "Ask questions grounded in retrieved Vāgartha verses and their dataset explanations.",
    )
    st.caption(
        "AI-generated interpretations are shown separately from the original dataset "
        "explanations. Dataset explanations may be imperfect and are not scholarly "
        "verification. Source names and record IDs below come directly from the index."
    )

    index, index_error = _load_index()
    if index_error:
        st.error(f"Could not load the saved semantic index: {index_error}")
        return
    if index is None:
        st.warning(
            "The saved semantic index is not built for the configured dataset and "
            "model. Build it once from the project root with `python -m rag.cli`."
        )
        return

    assistant_settings = load_config().get("assistant", {})
    llm_settings = assistant_settings.get("llm", {})
    assistant = None
    try:
        client = OpenAICompatibleClient(
            LLMSettings.from_environment(llm_settings)
        )
        assistant = RAGAssistant(
            index,
            client,
            minimum_similarity=float(
                assistant_settings.get("minimum_similarity", 0.30)
            ),
        )
    except LLMConfigurationError as error:
        st.info(
            f"{error} In PowerShell, set it for this terminal before starting "
            "Streamlit: `$env:VAGARTHA_LLM_API_KEY = '<your-api-key>'`."
        )
    except ValueError as error:
        st.error(f"Invalid assistant configuration: {error}")
        return
    messages = st.session_state.setdefault("knowledge_assistant_messages", [])
    if messages and st.button("Clear conversation", key="clear-knowledge-conversation"):
        messages.clear()
        st.rerun()

    question = st.chat_input(
        "Ask a question about the retrieved Sanskrit literature",
        disabled=assistant is None,
    )
    if question and assistant is not None:
        previous_messages = tuple(messages)
        messages.append({"role": "user", "content": question})
        try:
            with st.spinner("Retrieving evidence and generating an answer..."):
                result = assistant.ask(question, previous_messages)
        except (LLMError, OSError, RuntimeError, ValueError) as error:
            messages.append({"role": "error", "content": str(error)})
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "records": list(result.evidence),
                    "candidates": list(result.candidates),
                    "insufficient_evidence": result.insufficient_evidence,
                }
            )

    for message in messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        elif message["role"] == "assistant":
            _render_assistant_message(message)
        elif message["role"] == "error":
            with st.chat_message("assistant"):
                st.error(f"Could not answer this question: {message['content']}")
