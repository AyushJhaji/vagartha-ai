"""Sentence Transformer loading, text preparation, and normalized embeddings."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Sequence

import numpy as np


@dataclass(frozen=True)
class EmbeddingModelSpec:
    query_prefix: str = ""
    passage_prefix: str = ""


MODEL_SPECS = {
    "intfloat/multilingual-e5-small": EmbeddingModelSpec(
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
    "sentence-transformers/LaBSE": EmbeddingModelSpec(),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": (
        EmbeddingModelSpec()
    ),
}
EVALUATION_MODELS = tuple(MODEL_SPECS)
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EmbeddingRole = Literal["query", "passage"]


def model_spec(model_name: str) -> EmbeddingModelSpec:
    """Return a known model's query/passage conventions."""
    try:
        return MODEL_SPECS[model_name]
    except KeyError as error:
        raise ValueError(f"Unsupported embedding model: {model_name}") from error


@lru_cache(maxsize=1)
def load_embedding_model(model_name: str):
    """Load one Sentence Transformer model and reuse it within the process."""
    model_spec(model_name)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def encode_texts(
    model_name: str,
    texts: Sequence[str],
    role: EmbeddingRole,
    batch_size: int = 32,
    embedding_model: Any | None = None,
) -> np.ndarray:
    """Encode query or passage text as finite, L2-normalized float32 vectors."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not texts:
        raise ValueError("At least one text is required.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every text must be a non-empty string.")

    spec = model_spec(model_name)
    prefix = spec.query_prefix if role == "query" else spec.passage_prefix
    model = embedding_model or load_embedding_model(model_name)
    encoded = model.encode(
        [prefix + text for text in texts],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(encoded, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise RuntimeError("The embedding model returned an invalid vector shape.")
    if vectors.shape[1] < 1 or not np.isfinite(vectors).all():
        raise RuntimeError("The embedding model returned invalid vector values.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RuntimeError("The embedding model returned a zero-length vector.")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def split_passage(
    model_name: str,
    text: str,
    embedding_model: Any,
    overlap_tokens: int = 40,
) -> list[str]:
    """Split long text into overlapping token windows within model context."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Passage text must be a non-empty string.")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative.")

    tokenizer = getattr(embedding_model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("The embedding model does not expose a tokenizer.")

    maximum_length = int(getattr(embedding_model, "max_seq_length", 0))
    if maximum_length < 8:
        raise ValueError("The embedding model has an invalid maximum sequence length.")
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    verbose = getattr(tokenizer, "verbose", None)
    if verbose is not None:
        tokenizer.verbose = False
    try:
        def encode_without_special_tokens(value: str) -> list[int]:
            if backend_tokenizer is not None:
                return backend_tokenizer.encode(
                    value,
                    add_special_tokens=False,
                ).ids
            return tokenizer.encode(value, add_special_tokens=False)

        def decode_without_special_tokens(token_ids: list[int]) -> str:
            if backend_tokenizer is not None:
                return backend_tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                )
            return tokenizer.decode(token_ids, skip_special_tokens=True)

        prefix_tokens = len(
            encode_without_special_tokens(
                model_spec(model_name).passage_prefix,
            )
        )
        special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
        chunk_size = maximum_length - prefix_tokens - special_tokens
        if chunk_size < 1:
            raise ValueError("The model context is too short to encode passages.")

        token_ids = encode_without_special_tokens(text)
        if len(token_ids) <= chunk_size:
            return [text]

        overlap = min(overlap_tokens, chunk_size // 4)
        step = chunk_size - overlap
        chunks = []
        for start in range(0, len(token_ids), step):
            chunk_ids = token_ids[start : start + chunk_size]
            if not chunk_ids:
                break
            chunks.append(decode_without_special_tokens(chunk_ids))
            if start + chunk_size >= len(token_ids):
                break
        return chunks
    finally:
        if verbose is not None:
            tokenizer.verbose = verbose
