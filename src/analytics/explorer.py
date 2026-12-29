"""Reusable, read-only search, comparison, and clustering analysis functions."""

from collections import Counter
from functools import lru_cache
import random
import unicodedata
from typing import Any, Sequence

from datasets import Dataset

from analytics.eda import tokenize_sanskrit


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEARCH_FIELDS = ("shloka", "explanation")


def _iter_records(
    dataset: Dataset,
    sources: Sequence[str] | None = None,
    batch_size: int = 1000,
):
    allowed_sources = set(sources or ())
    columns = list(dataset.column_names)
    record_index = 0
    for batch in dataset.iter(batch_size=batch_size):
        batch_length = len(next(iter(batch.values()), []))
        for row_index in range(batch_length):
            row = {column: batch[column][row_index] for column in columns}
            current_index = record_index
            record_index += 1
            if allowed_sources and row["source"] not in allowed_sources:
                continue
            yield current_index, row


def get_sources(dataset: Dataset) -> list[str]:
    """Return distinct, non-empty source labels exactly as stored in the dataset."""
    return sorted(
        {
            row["source"]
            for _, row in _iter_records(dataset)
            if isinstance(row["source"], str) and row["source"].strip()
        }
    )


def search_records(
    dataset: Dataset,
    query: str = "",
    sources: Sequence[str] | None = None,
    fields: Sequence[str] = SEARCH_FIELDS,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Case-insensitively search selected text columns and return a page of records."""
    if limit < 1 or offset < 0:
        raise ValueError("limit must be positive and offset cannot be negative")
    invalid_fields = set(fields) - set(SEARCH_FIELDS)
    if invalid_fields:
        raise ValueError("Search fields must be shloka and/or explanation.")

    normalized_query = unicodedata.normalize("NFC", query).casefold().strip()
    matches: list[dict[str, Any]] = []
    total_matches = 0
    for record_index, row in _iter_records(dataset, sources):
        if normalized_query and not any(
            normalized_query
            in unicodedata.normalize("NFC", str(row[field] or "")).casefold()
            for field in fields
        ):
            continue
        if total_matches >= offset and len(matches) < limit:
            matches.append({"record_index": record_index, **row})
        total_matches += 1
    return {"total_matches": total_matches, "records": matches}


def search_sanskrit_token(
    dataset: Dataset,
    token: str,
    sources: Sequence[str] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Find exact NFC-normalized Devanāgarī tokens in verse text."""
    normalized_token = unicodedata.normalize("NFC", token.strip())
    if not normalized_token:
        raise ValueError("Enter a Sanskrit token to search.")
    if tokenize_sanskrit(normalized_token) != [normalized_token]:
        raise ValueError("Enter one Devanāgarī token without spaces or punctuation.")
    if limit < 1:
        raise ValueError("limit must be positive")

    matches: list[dict[str, Any]] = []
    total_matches = 0
    for record_index, row in _iter_records(dataset, sources):
        shloka = row["shloka"]
        if not isinstance(shloka, str) or normalized_token not in tokenize_sanskrit(shloka):
            continue
        if len(matches) < limit:
            matches.append({"record_index": record_index, **row})
        total_matches += 1
    return {"total_matches": total_matches, "records": matches}


def token_frequencies(
    dataset: Dataset,
    sources: Sequence[str] | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """Count normalized Devanāgarī tokens in shloka for optional source filters."""
    if limit < 1:
        raise ValueError("limit must be positive")

    counts: Counter[str] = Counter()
    for _, row in _iter_records(dataset, sources):
        shloka = row["shloka"]
        if isinstance(shloka, str):
            counts.update(tokenize_sanskrit(shloka))
    return [
        {"token": token, "count": count}
        for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[
            :limit
        ]
    ]


def explore_terms(
    dataset: Dataset,
    terms: Sequence[str],
    sources: Sequence[str] | None = None,
    record_limit: int = 100,
) -> dict[str, Any]:
    """Count user-supplied literal phrases in explanations or Sanskrit verses."""
    normalized_terms = list(
        dict.fromkeys(
            unicodedata.normalize("NFC", term.strip())
            for term in terms
            if term.strip()
        )
    )
    if not normalized_terms:
        raise ValueError("Enter at least one term or phrase.")
    if record_limit < 1:
        raise ValueError("record_limit must be positive")

    counts = {term: 0 for term in normalized_terms}
    sources_by_term: dict[str, Counter[str]] = {
        term: Counter() for term in normalized_terms
    }
    records: list[dict[str, Any]] = []
    for record_index, row in _iter_records(dataset, sources):
        haystack = " ".join(
            str(row[field] or "")
            for field in SEARCH_FIELDS
        )
        normalized_haystack = unicodedata.normalize("NFC", haystack).casefold()
        found_terms = [
            term for term in normalized_terms if term.casefold() in normalized_haystack
        ]
        if not found_terms:
            continue
        for term in found_terms:
            counts[term] += 1
            if row["source"]:
                sources_by_term[term][row["source"]] += 1
        if len(records) < record_limit:
            records.append(
                {"record_index": record_index, "matched_terms": found_terms, **row}
            )

    return {
        "terms": [
            {
                "term": term,
                "matching_records": counts[term],
                "source_counts": [
                    {"source": source, "records": count}
                    for source, count in sources_by_term[term].most_common()
                ],
            }
            for term in normalized_terms
        ],
        "records": records,
        "record_limit": record_limit,
    }


def sample_records(
    dataset: Dataset,
    sources: Sequence[str] | None = None,
    sample_size: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return a deterministic reservoir sample without modifying the dataset."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")

    generator = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for seen, (record_index, row) in enumerate(_iter_records(dataset, sources), start=1):
        item = {"record_index": record_index, **row}
        if len(sample) < sample_size:
            sample.append(item)
            continue
        replacement_index = generator.randrange(seen)
        if replacement_index < sample_size:
            sample[replacement_index] = item
    generator.shuffle(sample)
    return sample


def compare_sources(
    dataset: Dataset,
    sources: Sequence[str],
    token_limit: int = 15,
) -> list[dict[str, Any]]:
    """Compare selected actual source labels by lengths and Sanskrit token counts."""
    if token_limit < 1:
        raise ValueError("token_limit must be positive")

    selected_sources = list(dict.fromkeys(sources))
    if not selected_sources:
        return []
    summaries: dict[str, dict[str, Any]] = {
        source: {
            "source": source,
            "records": 0,
            "shloka_lengths": [],
            "explanation_lengths": [],
            "tokens": Counter(),
        }
        for source in selected_sources
    }
    for _, row in _iter_records(dataset, selected_sources):
        summary = summaries[row["source"]]
        summary["records"] += 1
        if isinstance(row["shloka"], str):
            summary["shloka_lengths"].append(len(row["shloka"]))
            summary["tokens"].update(tokenize_sanskrit(row["shloka"]))
        if isinstance(row["explanation"], str):
            summary["explanation_lengths"].append(len(row["explanation"]))

    results = []
    for source in selected_sources:
        summary = summaries[source]
        verses = summary.pop("shloka_lengths")
        explanations = summary.pop("explanation_lengths")
        tokens = summary.pop("tokens")
        summary["mean_shloka_length"] = (
            round(sum(verses) / len(verses), 2) if verses else None
        )
        summary["mean_explanation_length"] = (
            round(sum(explanations) / len(explanations), 2) if explanations else None
        )
        summary["frequent_tokens"] = [
            {"token": token, "count": count}
            for token, count in tokens.most_common(token_limit)
        ]
        results.append(summary)
    return results


@lru_cache(maxsize=1)
def _load_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def cluster_embeddings(
    records: Sequence[dict[str, Any]],
    embeddings: Any,
    cluster_count: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster supplied embedding vectors and return PCA coordinates for plotting."""
    if cluster_count < 2:
        raise ValueError("Choose at least two clusters.")
    if cluster_count > len(records):
        raise ValueError("Cluster count cannot exceed the number of records.")
    if len(embeddings) != len(records):
        raise ValueError("Provide one embedding vector per record.")

    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    model = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10)
    with threadpool_limits(limits=1):
        labels = model.fit_predict(embeddings)
        coordinates = PCA(n_components=2, random_state=seed).fit_transform(embeddings)

    clustered_records = []
    cluster_counts: Counter[int] = Counter()
    for record, label, coordinate in zip(records, labels, coordinates):
        cluster_id = int(label)
        cluster_counts[cluster_id] += 1
        clustered_records.append(
            {
                **record,
                "cluster": cluster_id,
                "x": float(coordinate[0]),
                "y": float(coordinate[1]),
            }
        )
    return {
        "records": clustered_records,
        "clusters": [
            {"cluster": cluster_id, "records": cluster_counts[cluster_id]}
            for cluster_id in sorted(cluster_counts)
        ],
        "model": None,
    }


def semantic_cluster(
    records: Sequence[dict[str, Any]],
    cluster_count: int,
    text_field: str = "explanation",
    model_name: str = EMBEDDING_MODEL,
    seed: int = 42,
) -> dict[str, Any]:
    """Embed a bounded record sample and cluster it with K-means."""
    if not records:
        raise ValueError("No records are available to cluster.")
    if any(not isinstance(record.get(text_field), str) for record in records):
        raise ValueError(f"Every record must have text in the {text_field!r} field.")
    if cluster_count < 2 or cluster_count > len(records):
        raise ValueError("Cluster count must be between 2 and the sample size.")

    model = _load_embedding_model(model_name)
    embeddings = model.encode(
        [record[text_field] for record in records],
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    result = cluster_embeddings(records, embeddings, cluster_count, seed)
    result["model"] = model_name
    result["text_field"] = text_field
    return result
