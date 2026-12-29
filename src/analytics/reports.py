"""Markdown and JSON report writers for Vāgartha EDA."""

import json
from pathlib import Path
from typing import Any


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format calculated EDA metrics as a readable Markdown report."""
    lines = [
        "# Vāgartha exploratory data analysis",
        "",
        f"- **Dataset:** `{report.get('dataset') or 'sarvamai/vagartha'}`",
        f"- **Split:** `{report.get('split') or 'train'}`",
        f"- **Total records:** {report['total_records']:,}",
        f"- **Unique sources:** {report['unique_sources']:,}",
        f"- **Exact duplicate records (beyond first occurrence):** "
        f"{report['duplicate_records']:,}",
        f"- **Duplicate groups:** {report['duplicate_groups']:,}",
        f"- **Unique Sanskrit tokens:** {report['unique_sanskrit_tokens']:,}",
        "",
        "## Missing values",
        "",
        "| Column | Null | Blank/whitespace |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(
        f"| `{column}` | {counts['null']:,} | {counts['blank']:,} |"
        for column, counts in report["missing_values"].items()
    )

    lines.extend(["", "## Length distributions", ""])
    for key, title in (
        ("shloka_length", "Sanskrit verse length"),
        ("explanation_length", "Explanation length"),
    ):
        summary = report[key]
        lines.extend(
            [
                f"### {title}",
                "",
                f"- Measured in: {summary['unit']}",
                f"- Non-null records: {summary['count']:,}",
                f"- Mean: {summary['mean']}",
                f"- Median: {summary['median']}",
                f"- Minimum / maximum: {summary['min']} / {summary['max']}",
                "- Percentiles: "
                + ", ".join(
                    f"{name.upper()} {value}"
                    for name, value in summary["percentiles"].items()
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Most frequent Sanskrit tokens",
            "",
            "Tokens are NFC-normalized runs of Devanāgarī letters and combining marks "
            "from `shloka`; punctuation, whitespace, and digits are excluded.",
            "",
            "| Rank | Token | Occurrences |",
            "| ---: | --- | ---: |",
        ]
    )
    lines.extend(
        f"| {index} | {item['token']} | {item['count']:,} |"
        for index, item in enumerate(report["frequent_tokens"], start=1)
    )

    lines.extend(
        [
            "",
            "## Most frequent source categories",
            "",
            "A category is the first slash-delimited segment of a taxonomy path. "
            "Flat source labels remain their own category.",
            "",
            "| Rank | Category | Records |",
            "| ---: | --- | ---: |",
        ]
    )
    lines.extend(
        f"| {index} | `{item['category']}` | {item['records']:,} |"
        for index, item in enumerate(report["source_categories"][:25], start=1)
    )

    lines.extend(
        [
            "",
            "## Source-wise record counts",
            "",
            "| Rank | Source | Records |",
            "| ---: | --- | ---: |",
        ]
    )
    lines.extend(
        f"| {index} | `{item['source']}` | {item['records']:,} |"
        for index, item in enumerate(report["source_counts"], start=1)
    )

    lines.extend(["", "## Findings", ""])
    missing_count = sum(
        counts["null"] + counts["blank"]
        for counts in report["missing_values"].values()
    )
    if missing_count == 0:
        lines.append("- No null or blank values were found in the scanned columns.")
    else:
        lines.append(f"- The scan found {missing_count:,} null or blank values.")
    lines.append(
        f"- {report['duplicate_records']:,} repeated full-row records were found "
        f"across {report['duplicate_groups']:,} duplicate groups."
    )
    top_categories = report["source_categories"][:2]
    if top_categories and report["total_records"]:
        category_summary = ", ".join(
            f"`{item['category']}` ({item['records'] / report['total_records']:.1%})"
            for item in top_categories
        )
        lines.append(f"- The largest source categories are {category_summary}.")
    verse_lengths = report["shloka_length"]
    if verse_lengths["count"]:
        lines.append(
            f"- Verse lengths range from {verse_lengths['min']:,} to "
            f"{verse_lengths['max']:,} code points (median "
            f"{verse_lengths['median']:,}); the maximum is worth checking for "
            "multi-verse or unusually long records."
        )
    if report["frequent_tokens"]:
        token = report["frequent_tokens"][0]
        lines.append(
            f"- The most frequent surface token is **{token['token']}** "
            f"({token['count']:,} occurrences); counts are un-lemmatized."
        )

    lines.extend(["", "## Generated outputs", ""])
    for label, path in report.get("outputs", {}).items():
        lines.append(f"- **{label}:** `{path}`")
    lines.extend(
        [
            "",
            "## Method and interpretation",
            "",
            "- The input Hugging Face dataset is read in batches and is not modified.",
            "- Duplicate records are exact full-row matches across all dataset columns; "
            "the duplicate count excludes the first occurrence in each duplicate group.",
            "- String lengths count Unicode code points (Python `len`), not grapheme "
            "clusters or bytes.",
            "- Length percentiles use linear interpolation between adjacent sorted values.",
            "- The source-category rule is a convenient taxonomy grouping, not a "
            "scholarly classification.",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(
    report: dict[str, Any],
    markdown_path: str | Path,
    json_path: str | Path,
) -> None:
    """Write Markdown and JSON reports, creating parent directories."""
    markdown_file = Path(markdown_path)
    json_file = Path(json_path)
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.write_text(render_markdown_report(report), encoding="utf-8")
    json_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
