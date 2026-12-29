"""Hugging Face Datasets loading helpers."""

from typing import Any

from datasets import Dataset, load_dataset


EXPECTED_COLUMNS = ("source", "shloka", "explanation")


def load_vagartha(
    dataset_name: str = "sarvamai/vagartha",
    split: str = "train",
    cache_dir: str | None = None,
) -> Dataset:
    """Download/cache and return one Vāgartha split as a Hugging Face Dataset."""
    dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)

    missing_columns = set(EXPECTED_COLUMNS) - set(dataset.column_names)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return dataset
