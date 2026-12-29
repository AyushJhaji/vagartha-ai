"""Read-only exploratory analysis functions for Hugging Face datasets."""

from collections import Counter
import hashlib
import math
import unicodedata
from typing import Any

from datasets import Dataset


REQUIRED_COLUMNS = ("source", "shloka", "explanation")
HISTOGRAM_BINS = 40


def tokenize_sanskrit(text: str) -> list[str]:
    """Return NFC-normalized Devanagari word tokens, excluding numerals/punctuation."""
    tokens: list[str] = []
    current: list[str] = []

    def finish_token() -> None:
        if current:
            tokens.append("".join(current))
            current.clear()

    for character in unicodedata.normalize("NFC", text):
        codepoint = ord(character)
        in_devanagari = 0x0900 <= codepoint <= 0x097F or 0x1CD0 <= codepoint <= 0x1CFF
        category = unicodedata.category(character)
        if in_devanagari and category.startswith("L"):
            current.append(character)
        elif in_devanagari and category.startswith("M") and current:
            current.append(character)
        else:
            finish_token()

    finish_token()
    return tokens


def _row_fingerprint(row: dict[str, Any], columns: list[str]) -> bytes:
    """Hash a full row without retaining its potentially large text in memory."""
    digest = hashlib.sha256()
    for column in columns:
        value = row[column]
        if value is None:
            digest.update(b"\x00")
            continue

        encoded = str(value).encode("utf-8")
        digest.update(b"\x01")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.digest()


def _quantile(sorted_values: list[int], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    lower = sorted_values[lower_index]
    upper = sorted_values[upper_index]
    return round(lower + (upper - lower) * (position - lower_index), 2)


def _length_summary(lengths: list[int]) -> dict[str, Any]:
    ordered = sorted(lengths)
    if not ordered:
        return {
            "count": 0,
            "unit": "Unicode code points",
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "percentiles": {},
            "histogram": [],
        }

    lower = ordered[0]
    upper = ordered[-1]
    bin_width = max((upper - lower + 1) / HISTOGRAM_BINS, 1)
    counts = [0] * HISTOGRAM_BINS
    for length in ordered:
        index = min(int((length - lower) / bin_width), HISTOGRAM_BINS - 1)
        counts[index] += 1

    histogram = [
        {
            "start": round(lower + index * bin_width, 2),
            "end": round(lower + (index + 1) * bin_width, 2),
            "count": count,
        }
        for index, count in enumerate(counts)
    ]

    return {
        "count": len(ordered),
        "unit": "Unicode code points",
        "mean": round(sum(ordered) / len(ordered), 2),
        "median": _quantile(ordered, 0.5),
        "min": lower,
        "max": upper,
        "percentiles": {
            f"p{percentile}": _quantile(ordered, percentile / 100)
            for percentile in (25, 50, 75, 90, 95, 99)
        },
        "histogram": histogram,
    }


def _source_category(source: str) -> str:
    """Use a taxonomy path's first segment, or a flat source's own label."""
    return source.split("/", maxsplit=1)[0] if "/" in source else source


def analyze_dataset(
    dataset: Dataset,
    batch_size: int = 1000,
    token_limit: int = 50,
) -> dict[str, Any]:
    """Calculate dataset-level EDA without modifying the input dataset."""
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    if token_limit < 1:
        raise ValueError("token_limit must be greater than zero")

    columns = list(dataset.column_names)
    missing_columns = set(REQUIRED_COLUMNS) - set(columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(sorted(missing_columns))
        )

    missing_values = {
        column: {"null": 0, "blank": 0}
        for column in columns
    }
    source_counts: Counter[str] = Counter()
    source_categories: Counter[str] = Counter()
    source_values: set[str] = set()
    token_counts: Counter[str] = Counter()
    row_fingerprints: Counter[bytes] = Counter()
    shloka_lengths: list[int] = []
    explanation_lengths: list[int] = []
    scanned_records = 0

    for batch in dataset.iter(batch_size=batch_size):
        batch_length = len(next(iter(batch.values()), []))
        scanned_records += batch_length

        for row_index in range(batch_length):
            row = {column: batch[column][row_index] for column in columns}

            for column, value in row.items():
                if value is None:
                    missing_values[column]["null"] += 1
                elif isinstance(value, str) and not value.strip():
                    missing_values[column]["blank"] += 1

            source = row["source"]
            if source is None:
                source_counts["(null source)"] += 1
                source_categories["(null source)"] += 1
            elif not source.strip():
                source_counts["(blank source)"] += 1
                source_categories["(blank source)"] += 1
            else:
                source_counts[source] += 1
                source_values.add(source)
                source_categories[_source_category(source)] += 1

            shloka = row["shloka"]
            if isinstance(shloka, str):
                shloka_lengths.append(len(shloka))
                token_counts.update(tokenize_sanskrit(shloka))

            explanation = row["explanation"]
            if isinstance(explanation, str):
                explanation_lengths.append(len(explanation))

            row_fingerprints[_row_fingerprint(row, columns)] += 1

    duplicate_groups = sum(count > 1 for count in row_fingerprints.values())
    duplicate_records = sum(count - 1 for count in row_fingerprints.values() if count > 1)

    return {
        "dataset": getattr(getattr(dataset, "info", None), "dataset_name", None),
        "split": str(dataset.split) if getattr(dataset, "split", None) is not None else None,
        "total_records": scanned_records,
        "unique_sources": len(source_values),
        "missing_values": missing_values,
        "duplicate_records": duplicate_records,
        "duplicate_groups": duplicate_groups,
        "shloka_length": _length_summary(shloka_lengths),
        "explanation_length": _length_summary(explanation_lengths),
        "source_counts": [
            {"source": source, "records": count}
            for source, count in source_counts.most_common()
        ],
        "source_categories": [
            {"category": category, "records": count}
            for category, count in source_categories.most_common()
        ],
        "unique_sanskrit_tokens": len(token_counts),
        "frequent_tokens": [
            {"token": token, "count": count}
            for token, count in sorted(
                token_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[:token_limit]
        ],
    }
