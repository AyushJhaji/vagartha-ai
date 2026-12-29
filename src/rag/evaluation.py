"""Retrieval metrics and model comparison on a reviewed query set."""

from collections import defaultdict
import gc
import math
from typing import Any, Sequence

import faiss
import numpy as np

from nlp.embeddings import (
    EVALUATION_MODELS,
    encode_texts,
    load_embedding_model,
    split_passage,
)


METRIC_NAMES = ("hit_at_1", "recall_at_5", "mrr_at_5", "ndcg_at_5")


def _ranked_metrics(
    ranked_record_ids: Sequence[int],
    relevant_record_ids: set[int],
    cutoff: int = 5,
) -> dict[str, float]:
    ranked = list(ranked_record_ids[:cutoff])
    ranks = [
        rank
        for rank, record_id in enumerate(ranked, start=1)
        if record_id in relevant_record_ids
    ]
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    ideal_count = min(len(relevant_record_ids), cutoff)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        "hit_at_1": float(bool(ranks) and ranks[0] == 1),
        "recall_at_5": len(ranks) / len(relevant_record_ids),
        "mrr_at_5": 1 / ranks[0] if ranks else 0.0,
        "ndcg_at_5": dcg / idcg if idcg else 0.0,
    }


def _average_metrics(items: Sequence[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {name: 0.0 for name in METRIC_NAMES}
    return {
        name: round(sum(item[name] for item in items) / len(items), 4)
        for name in METRIC_NAMES
    }


def evaluate_retrieval_models(
    dataset: Any,
    candidate_record_ids: Sequence[int],
    queries: Sequence[dict[str, Any]],
    model_names: Sequence[str] = EVALUATION_MODELS,
    cutoff: int = 5,
) -> dict[str, Any]:
    """Compare normalized dense retrieval across manually reviewed candidate rows."""
    if not candidate_record_ids or not queries:
        raise ValueError("The evaluation set needs candidate records and queries.")
    if cutoff != 5:
        raise ValueError("This project evaluates the required top-five results.")
    if len(set(candidate_record_ids)) != len(candidate_record_ids):
        raise ValueError("Candidate record IDs must be unique.")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("Provide one or more distinct embedding models.")
    unsupported = set(model_names) - set(EVALUATION_MODELS)
    if unsupported:
        raise ValueError("Unsupported evaluation models: " + ", ".join(sorted(unsupported)))

    candidates = {}
    for record_id in candidate_record_ids:
        if not isinstance(record_id, int) or not 0 <= record_id < len(dataset):
            raise ValueError(f"Unknown candidate record ID: {record_id}")
        row = dataset[record_id]
        candidates[record_id] = {
            "record_id": record_id,
            "source": row["source"],
            "shloka": row["shloka"],
            "explanation": row["explanation"],
        }

    candidate_set = set(candidates)
    for query in queries:
        relevant = set(query.get("relevant_record_ids", ()))
        if not query.get("text", "").strip():
            raise ValueError(f"Query {query.get('id', '?')} has no text.")
        if not relevant or not relevant <= candidate_set:
            raise ValueError(
                f"Query {query.get('id', '?')} has invalid reviewed record IDs."
            )
        if query.get("language") not in {"en", "sa"}:
            raise ValueError(
                f"Query {query.get('id', '?')} language must be 'en' or 'sa'."
            )

    model_results = []
    for model_name in model_names:
        model = load_embedding_model(model_name)
        passage_texts = []
        vector_metadata = []
        for record_id, record in candidates.items():
            for field in ("shloka", "explanation"):
                chunks = split_passage(model_name, record[field], model)
                for chunk_index, chunk in enumerate(chunks):
                    passage_texts.append(chunk)
                    vector_metadata.append((record_id, field, chunk_index))

        passage_vectors = encode_texts(
            model_name,
            passage_texts,
            role="passage",
            embedding_model=model,
        )
        candidate_index = faiss.IndexFlatIP(passage_vectors.shape[1])
        candidate_index.add(passage_vectors)

        query_vectors = encode_texts(
            model_name,
            [query["text"] for query in queries],
            role="query",
            embedding_model=model,
        )
        query_results = []
        for query, query_vector in zip(queries, query_vectors):
            scores, positions = candidate_index.search(
                query_vector.reshape(1, -1),
                candidate_index.ntotal,
            )
            best_by_record: dict[int, tuple[float, str, int]] = {}
            for score, position in zip(scores[0], positions[0]):
                record_id, field, chunk_index = vector_metadata[int(position)]
                previous = best_by_record.get(record_id)
                if previous is None or float(score) > previous[0]:
                    best_by_record[record_id] = (
                        float(score),
                        field,
                        chunk_index,
                    )
            ranked = sorted(
                best_by_record.items(),
                key=lambda item: (-item[1][0], item[0]),
            )
            relevant = set(query["relevant_record_ids"])
            metrics = _ranked_metrics(
                [record_id for record_id, _ in ranked],
                relevant,
                cutoff,
            )
            query_results.append(
                {
                    "query_id": query["id"],
                    "language": query["language"],
                    "text": query["text"],
                    "relevant_record_ids": sorted(relevant),
                    "metrics": metrics,
                    "ranked_results": [
                        {
                            "record_id": record_id,
                            "source": candidates[record_id]["source"],
                            "similarity": round(score, 6),
                            "matched_field": field,
                            "matched_chunk": chunk_index,
                        }
                        for record_id, (score, field, chunk_index) in ranked[:cutoff]
                    ],
                }
            )

        by_language = defaultdict(list)
        for result in query_results:
            by_language[result["language"]].append(result["metrics"])
        model_results.append(
            {
                "model": model_name,
                "embedding_dimension": int(passage_vectors.shape[1]),
                "candidate_record_count": len(candidates),
                "candidate_passage_count": len(passage_texts),
                "overall": _average_metrics(
                    [result["metrics"] for result in query_results]
                ),
                "by_language": {
                    language: _average_metrics(language_metrics)
                    for language, language_metrics in sorted(by_language.items())
                },
                "queries": query_results,
            }
        )
        del candidate_index, passage_vectors, passage_texts, query_vectors
        del vector_metadata, model
        load_embedding_model.cache_clear()
        gc.collect()

    return {
        "cutoff": cutoff,
        "candidate_record_ids": list(candidate_record_ids),
        "query_count": len(queries),
        "models": model_results,
    }
