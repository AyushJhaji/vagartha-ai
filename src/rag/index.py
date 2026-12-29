"""Persistent FAISS retrieval over Sanskrit verses and English explanations."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from typing import Any, Callable, Sequence

import faiss
import numpy as np

from nlp.embeddings import encode_texts, load_embedding_model, model_spec, split_passage


INDEX_FORMAT_VERSION = 1
INDEX_FILES = (
    "index.faiss",
    "metadata.sqlite",
    "source_codes.bin",
    "vector_records.bin",
    "sources.json",
)
SOURCE_DTYPE = np.dtype("<u2")
RECORD_DTYPE = np.dtype("<i8")
DEFAULT_TOP_K = 5


def dataset_fingerprint(dataset: Any, dataset_name: str, split: str) -> str:
    """Return a cache key tied to dataset identity and its Hugging Face fingerprint."""
    data_fingerprint = getattr(dataset, "_fingerprint", None)
    if not isinstance(data_fingerprint, str) or not data_fingerprint:
        columns = tuple(getattr(dataset, "column_names", ()))
        row_count = len(dataset)
        data_fingerprint = f"{row_count}:{','.join(columns)}"
    identity = "\0".join((dataset_name, split, data_fingerprint))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def index_directory(
    index_root: str | Path,
    model_name: str,
    fingerprint: str,
) -> Path:
    """Build a stable, model- and dataset-specific artifact path."""
    model_slug = re.sub(r"[^a-zA-Z0-9]+", "-", model_name).strip("-").lower()
    return Path(index_root) / f"{model_slug}-{fingerprint[:16]}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _connect_metadata(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


class SemanticSearchIndex:
    """A loaded FAISS index with verified local metadata and source filters."""

    def __init__(
        self,
        artifact_dir: Path,
        faiss_index: Any,
        sources: Sequence[str],
        source_codes: np.ndarray,
        vector_records: np.ndarray,
        manifest: dict[str, Any],
    ) -> None:
        self.artifact_dir = artifact_dir
        self._index = faiss_index
        self.sources = tuple(sources)
        self._source_codes = source_codes
        self._vector_records = vector_records
        self._manifest = manifest
        self.model_name = manifest["embedding_model"]
        self.record_count = int(manifest["record_count"])
        self.vector_count = int(manifest["vector_count"])

    def search(
        self,
        query: str,
        sources: Sequence[str] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """Return the highest-scoring unique records for an English or Sanskrit query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a non-empty semantic search query.")
        if not 1 <= top_k <= DEFAULT_TOP_K:
            raise ValueError(f"top_k must be between 1 and {DEFAULT_TOP_K}.")
        query_vector = encode_texts(self.model_name, [query], role="query")
        return self._search_vector(query_vector, sources, top_k)

    def recommend_similar(
        self,
        record_id: int,
        sources: Sequence[str] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """Recommend records near a stored verse, excluding the input record."""
        if not 1 <= top_k <= DEFAULT_TOP_K:
            raise ValueError(f"top_k must be between 1 and {DEFAULT_TOP_K}.")
        if not isinstance(record_id, int) or not 0 <= record_id < self.record_count:
            raise ValueError(f"Unknown record ID: {record_id}")

        with closing(
            _connect_metadata(self.artifact_dir / "metadata.sqlite")
        ) as connection:
            row = connection.execute(
                "SELECT vector_id FROM vectors "
                "WHERE record_id = ? AND field = 'shloka' AND chunk_index = 0",
                (record_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Record ID {record_id} has no indexed Sanskrit verse.")

        query_vector = np.asarray(
            self._index.reconstruct(int(row[0])),
            dtype=np.float32,
        ).reshape(1, -1)
        return self._search_vector(
            query_vector,
            sources,
            top_k,
            exclude_record_id=record_id,
        )

    def _search_vector(
        self,
        query_vector: np.ndarray,
        sources: Sequence[str] | None,
        top_k: int,
        exclude_record_id: int | None = None,
    ) -> list[dict[str, Any]]:
        selected_sources = set(sources or ())
        unknown_sources = selected_sources - set(self.sources)
        if unknown_sources:
            raise ValueError(
                "Unknown source label(s): " + ", ".join(sorted(unknown_sources))
            )

        vector = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        if vector.shape[1] != self._index.d:
            raise ValueError("Query embedding dimension does not match the saved index.")

        candidate_count = min(self.vector_count, max(32, top_k * 8))
        best_by_record: dict[int, tuple[float, int]] = {}
        while candidate_count:
            scores, vector_ids = self._index.search(vector, candidate_count)
            for score, raw_vector_id in zip(scores[0], vector_ids[0]):
                vector_id = int(raw_vector_id)
                if vector_id < 0:
                    continue
                record_id = int(self._vector_records[vector_id])
                if record_id == exclude_record_id:
                    continue
                source_code = int(self._source_codes[record_id])
                if selected_sources and self.sources[source_code] not in selected_sources:
                    continue
                current = best_by_record.get(record_id)
                if current is None or float(score) > current[0]:
                    best_by_record[record_id] = (float(score), vector_id)

            if len(best_by_record) >= top_k or candidate_count >= self.vector_count:
                break
            candidate_count = min(self.vector_count, candidate_count * 2)

        ranked = sorted(
            best_by_record.items(),
            key=lambda item: (-item[1][0], item[0]),
        )[:top_k]
        return self._materialize(ranked)

    def _materialize(
        self,
        ranked: Sequence[tuple[int, tuple[float, int]]],
    ) -> list[dict[str, Any]]:
        results = []
        with closing(
            _connect_metadata(self.artifact_dir / "metadata.sqlite")
        ) as connection:
            for record_id, (score, vector_id) in ranked:
                row = connection.execute(
                    """
                    SELECT r.record_id, r.source, r.shloka, r.explanation,
                           v.field, v.chunk_index
                    FROM records AS r
                    JOIN vectors AS v ON v.record_id = r.record_id
                    WHERE v.vector_id = ?
                    """,
                    (vector_id,),
                ).fetchone()
                if row is None:
                    raise RuntimeError(
                        f"Saved metadata is missing vector ID {vector_id}."
                    )
                results.append(
                    {
                        "record_id": int(row[0]),
                        "source": row[1],
                        "shloka": row[2],
                        "explanation": row[3],
                        "similarity": score,
                        "matched_field": row[4],
                        "matched_chunk": int(row[5]),
                    }
                )
        return results


def load_semantic_index(
    artifact_dir: str | Path,
    expected_model: str | None = None,
    expected_dataset_fingerprint: str | None = None,
) -> SemanticSearchIndex:
    """Verify local artifacts before loading the non-pickle FAISS/SQLite files."""
    root = Path(artifact_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No semantic-search manifest found at {manifest_path}.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read semantic-search manifest: {error}") from error

    if manifest.get("format_version") != INDEX_FORMAT_VERSION:
        raise ValueError("The saved semantic-search index format is unsupported.")
    model_name = manifest.get("embedding_model")
    model_spec(model_name)
    if expected_model is not None and model_name != expected_model:
        raise ValueError("The saved index uses a different embedding model.")
    if (
        expected_dataset_fingerprint is not None
        and manifest.get("dataset_fingerprint") != expected_dataset_fingerprint
    ):
        raise ValueError("The saved index does not match the configured dataset.")

    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(INDEX_FILES):
        raise ValueError("The saved index manifest has an invalid artifact list.")
    for filename in INDEX_FILES:
        path = root / filename
        if path.parent != root or not path.is_file():
            raise ValueError(f"Saved index artifact is missing: {filename}")
        if _sha256_file(path) != files[filename]:
            raise ValueError(f"Saved index artifact failed its SHA-256 check: {filename}")

    try:
        sources = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read saved source labels: {error}") from error
    if (
        not isinstance(sources, list)
        or not all(isinstance(source, str) and source for source in sources)
        or len(set(sources)) != len(sources)
        or len(sources) > np.iinfo(SOURCE_DTYPE).max + 1
    ):
        raise ValueError("The saved source-label mapping is invalid.")

    record_count = manifest.get("record_count")
    vector_count = manifest.get("vector_count")
    dimension = manifest.get("dimension")
    if not all(isinstance(value, int) and value > 0 for value in (record_count, vector_count, dimension)):
        raise ValueError("The saved semantic-search dimensions are invalid.")
    source_codes = np.fromfile(root / "source_codes.bin", dtype=SOURCE_DTYPE)
    vector_records = np.fromfile(root / "vector_records.bin", dtype=RECORD_DTYPE)
    if (
        source_codes.size != record_count
        or vector_records.size != vector_count
        or (source_codes.size and int(source_codes.max()) >= len(sources))
        or (vector_records.size and int(vector_records.max()) >= record_count)
    ):
        raise ValueError("The saved source or vector mapping has an invalid shape.")

    try:
        faiss_index = faiss.read_index(str(root / "index.faiss"))
    except (RuntimeError, OSError) as error:
        raise ValueError(f"Could not load the saved FAISS index: {error}") from error
    if (
        faiss_index.ntotal != vector_count
        or faiss_index.d != dimension
        or faiss_index.metric_type != faiss.METRIC_INNER_PRODUCT
    ):
        raise ValueError("The saved FAISS index does not match its manifest.")

    metadata_path = root / "metadata.sqlite"
    try:
        with closing(_connect_metadata(metadata_path)) as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] != INDEX_FORMAT_VERSION:
                raise ValueError("The semantic-search metadata format is unsupported.")
            actual_records = connection.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            actual_vectors = connection.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Could not validate saved metadata: {error}") from error
    if actual_records != record_count or actual_vectors != vector_count:
        raise ValueError("Saved metadata row counts do not match the manifest.")

    return SemanticSearchIndex(
        root,
        faiss_index,
        sources,
        source_codes,
        vector_records,
        manifest,
    )


def build_semantic_index(
    dataset: Any,
    dataset_name: str,
    split: str,
    model_name: str,
    artifact_dir: str | Path,
    record_batch_size: int = 64,
    embedding_batch_size: int = 32,
    progress_callback: Callable[[int, int], None] | None = None,
    embedding_model: Any | None = None,
) -> SemanticSearchIndex:
    """Build once, persist an exact cosine-similarity FAISS index, and safely reload it."""
    if record_batch_size < 1 or embedding_batch_size < 1:
        raise ValueError("Batch sizes must be positive.")
    model_spec(model_name)
    fingerprint = dataset_fingerprint(dataset, dataset_name, split)
    target = Path(artifact_dir).resolve()
    if target.exists():
        return load_semantic_index(
            target,
            expected_model=model_name,
            expected_dataset_fingerprint=fingerprint,
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.building-", dir=target.parent)
    )
    try:
        index = _write_index(
            dataset,
            dataset_name,
            split,
            fingerprint,
            model_name,
            staging,
            record_batch_size,
            embedding_batch_size,
            progress_callback,
            embedding_model,
        )
        if target.exists():
            raise FileExistsError(f"Index target appeared during build: {target}")
        os.replace(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return load_semantic_index(
        target,
        expected_model=model_name,
        expected_dataset_fingerprint=fingerprint,
    )


def _write_index(
    dataset: Any,
    dataset_name: str,
    split: str,
    fingerprint: str,
    model_name: str,
    staging: Path,
    record_batch_size: int,
    embedding_batch_size: int,
    progress_callback: Callable[[int, int], None] | None,
    embedding_model: Any | None,
) -> None:
    model = embedding_model or load_embedding_model(model_name)
    dimension = int(model.get_sentence_embedding_dimension())
    if dimension < 1:
        raise ValueError("The embedding model returned an invalid vector dimension.")

    metadata_path = staging / "metadata.sqlite"
    connection = sqlite3.connect(metadata_path)
    connection.execute("PRAGMA journal_mode = DELETE")
    connection.execute("PRAGMA synchronous = FULL")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(f"PRAGMA user_version = {INDEX_FORMAT_VERSION}")
    connection.executescript(
        """
        CREATE TABLE records (
            record_id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            shloka TEXT NOT NULL,
            explanation TEXT NOT NULL
        );
        CREATE TABLE vectors (
            vector_id INTEGER PRIMARY KEY,
            record_id INTEGER NOT NULL REFERENCES records(record_id),
            field TEXT NOT NULL CHECK (field IN ('shloka', 'explanation')),
            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
            UNIQUE (record_id, field, chunk_index)
        );
        CREATE INDEX vectors_by_record_field
            ON vectors(record_id, field, chunk_index);
        """
    )

    faiss_index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
    source_to_code: dict[str, int] = {}
    source_labels: list[str] = []
    source_codes: list[int] = []
    vector_records: list[int] = []
    record_count = 0
    vector_count = 0
    total_records = len(dataset)

    try:
        for batch in dataset.iter(batch_size=record_batch_size):
            batch_length = len(next(iter(batch.values()), []))
            record_rows = []
            vector_rows = []
            passages = []
            for offset in range(batch_length):
                record_id = record_count
                row = {column: batch[column][offset] for column in dataset.column_names}
                source, shloka, explanation = (
                    row.get("source"),
                    row.get("shloka"),
                    row.get("explanation"),
                )
                if any(not isinstance(value, str) or not value.strip() for value in (source, shloka, explanation)):
                    raise ValueError(
                        f"Record {record_id} has a missing or blank searchable field."
                    )
                if source not in source_to_code:
                    source_code = len(source_labels)
                    if source_code > np.iinfo(SOURCE_DTYPE).max:
                        raise ValueError("The dataset has too many distinct source labels.")
                    source_to_code[source] = source_code
                    source_labels.append(source)
                source_codes.append(source_to_code[source])
                record_rows.append((record_id, source, shloka, explanation))

                for field, text in (("shloka", shloka), ("explanation", explanation)):
                    chunks = split_passage(model_name, text, model)
                    for chunk_index, chunk in enumerate(chunks):
                        vector_id = vector_count
                        vector_count += 1
                        passages.append(chunk)
                        vector_records.append(record_id)
                        vector_rows.append(
                            (vector_id, record_id, field, chunk_index)
                        )
                record_count += 1

            vectors = encode_texts(
                model_name,
                passages,
                role="passage",
                batch_size=embedding_batch_size,
                embedding_model=model,
            )
            if vectors.shape[1] != dimension:
                raise RuntimeError("Embedding dimensions changed while building the index.")
            vector_ids = np.arange(
                vector_count - len(passages),
                vector_count,
                dtype=np.int64,
            )
            faiss_index.add_with_ids(vectors, vector_ids)
            connection.executemany(
                "INSERT INTO records(record_id, source, shloka, explanation) "
                "VALUES (?, ?, ?, ?)",
                record_rows,
            )
            connection.executemany(
                "INSERT INTO vectors(vector_id, record_id, field, chunk_index) "
                "VALUES (?, ?, ?, ?)",
                vector_rows,
            )
            connection.commit()
            if progress_callback is not None:
                progress_callback(record_count, total_records)
    finally:
        connection.close()

    if record_count != total_records or not vector_count:
        raise RuntimeError("The saved index does not cover the complete dataset.")

    faiss.write_index(faiss_index, str(staging / "index.faiss"))
    np.asarray(source_codes, dtype=SOURCE_DTYPE).tofile(staging / "source_codes.bin")
    np.asarray(vector_records, dtype=RECORD_DTYPE).tofile(
        staging / "vector_records.bin"
    )
    (staging / "sources.json").write_text(
        json.dumps(source_labels, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    files = {filename: _sha256_file(staging / filename) for filename in INDEX_FILES}
    manifest = {
        "format_version": INDEX_FORMAT_VERSION,
        "dataset": dataset_name,
        "split": split,
        "dataset_fingerprint": fingerprint,
        "record_count": record_count,
        "vector_count": vector_count,
        "source_count": len(source_labels),
        "dimension": dimension,
        "embedding_model": model_name,
        "normalization": "l2",
        "similarity": "cosine",
        "indexed_fields": ["shloka", "explanation"],
        "explanation_chunk_overlap_tokens": 40,
        "files": files,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
