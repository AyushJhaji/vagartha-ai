"""Build or safely reuse the configured Vāgartha semantic-search index."""

from rag.index import build_semantic_index, dataset_fingerprint, index_directory
from vagartha_ai.config import load_config, resolve_project_path
from vagartha_ai.data_loader import load_vagartha


def main() -> None:
    config = load_config()
    dataset_settings = config.get("dataset", {})
    rag_settings = config.get("rag", {})
    dataset_name = dataset_settings.get("name", "sarvamai/vagartha")
    split = dataset_settings.get("split", "train")
    model_name = rag_settings.get(
        "embedding_model",
        "intfloat/multilingual-e5-small",
    )
    dataset = load_vagartha(
        dataset_name,
        split,
        dataset_settings.get("cache_dir"),
    )
    fingerprint = dataset_fingerprint(dataset, dataset_name, split)
    artifact_dir = index_directory(
        resolve_project_path(rag_settings.get("index_dir", "data/semantic_search")),
        model_name,
        fingerprint,
    )

    last_percent = -1

    def report_progress(processed: int, total: int) -> None:
        nonlocal last_percent
        percent = processed * 100 // total
        if percent != last_percent:
            print(f"Indexed {processed:,}/{total:,} records ({percent}%).", flush=True)
            last_percent = percent

    index = build_semantic_index(
        dataset,
        dataset_name,
        split,
        model_name,
        artifact_dir,
        record_batch_size=int(rag_settings.get("record_batch_size", 64)),
        embedding_batch_size=int(rag_settings.get("embedding_batch_size", 32)),
        progress_callback=report_progress,
    )
    print(
        f"Semantic index ready: {index.record_count:,} records, "
        f"{index.vector_count:,} vectors, model {index.model_name}."
    )
    print(f"Saved index: {artifact_dir}")


if __name__ == "__main__":
    main()
