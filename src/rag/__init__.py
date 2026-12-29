"""Reusable semantic retrieval and evaluation helpers."""

from rag.assistant import (
    AssistantResponse,
    LLMConfigurationError,
    LLMError,
    LLMSettings,
    OpenAICompatibleClient,
    RAGAssistant,
    build_context,
    build_messages,
)
from rag.index import (
    SemanticSearchIndex,
    build_semantic_index,
    dataset_fingerprint,
    index_directory,
    load_semantic_index,
)

__all__ = [
    "AssistantResponse",
    "LLMConfigurationError",
    "LLMError",
    "LLMSettings",
    "OpenAICompatibleClient",
    "RAGAssistant",
    "SemanticSearchIndex",
    "build_context",
    "build_semantic_index",
    "build_messages",
    "dataset_fingerprint",
    "index_directory",
    "load_semantic_index",
]
