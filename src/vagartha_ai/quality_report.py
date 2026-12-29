"""Full-split data quality summary and Markdown report generation."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

from datasets import Dataset


def inspect_dataset(
    dataset: Dataset,
    batch_size: int = 1000,
    sample_size: int = 3,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Measure null/blank values and source counts while iterating in batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    if sample_size < 0:
        raise ValueError("sample_size cannot be negative")

    columns = list(dataset.column_names)
    missing = {column: {"null": 0, "blank": 0} for column in columns}
    source_counts: Counter[str] = Counter()
    scanned_rows = 0

    for batch in dataset.iter(batch_size=batch_size):
        batch_length = len(next(iter(batch.values()), []))
        scanned_rows += batch_length
        for column in columns:
            for value in batch[column]:
                if value is None:
                    missing[column]["null"] += 1
                elif isinstance(value, str) and not value.strip():
                    missing[column]["blank"] += 1
        if "source" in batch:
            source_counts.update(value for value in batch["source"] if value is not None)

    return {
        "dataset": dataset_name
        or (
            getattr(dataset, "info", None).dataset_name
            if getattr(dataset, "info", None) is not None
            else None
        ),
        "split": str(dataset.split) if getattr(dataset, "split", None) is not None else None,
        "row_count": len(dataset),
        "scanned_rows": scanned_rows,
        "columns": [
            {
                "name": name,
                "dtype": getattr(dataset.features[name], "dtype", str(dataset.features[name])),
            }
            for name in columns
        ],
        "missing_values": missing,
        "source_count": len(source_counts),
        "source_distribution": [
            {"source": source, "rows": count}
            for source, count in source_counts.most_common()
        ],
        "samples": [
            {column: dataset[index][column] for column in columns}
            for index in range(min(sample_size, len(dataset)))
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render an inspection result as a readable Markdown report."""
    lines = [
        "# Vāgartha dataset quality report",
        "",
        f"- **Dataset:** `{report.get('dataset') or 'sarvamai/vagartha'}`",
        f"- **Split:** `{report.get('split') or 'train'}`",
        f"- **Rows:** {report['row_count']:,}",
        f"- **Rows scanned:** {report['scanned_rows']:,}",
        f"- **Distinct source values:** {report['source_count']:,}",
        "",
        "## Schema",
        "",
        "| Column | Hugging Face feature type |",
        "| --- | --- |",
    ]
    lines.extend(
        f"| `{column['name']}` | `{column['dtype']}` |"
        for column in report["columns"]
    )
    lines.extend(["", "## Missing values", "", "| Column | Null | Blank string |", "| --- | ---: | ---: |"])
    lines.extend(
        f"| `{column}` | {counts['null']:,} | {counts['blank']:,} |"
        for column, counts in report["missing_values"].items()
    )
    lines.extend(["", "## Source distribution", "", "| Source | Rows | Share |", "| --- | ---: | ---: |"])
    row_count = report["row_count"]
    lines.extend(
        f"| `{item['source']}` | {item['rows']:,} | "
        f"{(item['rows'] / row_count * 100) if row_count else 0:.2f}% |"
        for item in report["source_distribution"]
    )
    lines.extend(["", "## Sample records", ""])
    for index, sample in enumerate(report["samples"], start=1):
        lines.extend(
            [
                f"### Record {index}",
                "",
                "```json",
                json.dumps(sample, ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_reports(
    report: dict[str, Any],
    markdown_path: str | Path,
    json_path: str | Path | None = None,
) -> None:
    """Write Markdown and optional JSON outputs, creating parent directories."""
    markdown_file = Path(markdown_path)
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.write_text(render_markdown(report), encoding="utf-8")

    if json_path is not None:
        json_file = Path(json_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        json_file.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
