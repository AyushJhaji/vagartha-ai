"""Interactive Plotly visualizations for Vāgartha EDA results."""

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_dashboard_figure(report: dict[str, Any]) -> go.Figure:
    """Build a dashboard of length, source, category, and token distributions."""
    figure = make_subplots(
        rows=3,
        cols=2,
        specs=[[{}, {}], [{}, {}], [{"colspan": 2}, None]],
        subplot_titles=(
            "Sanskrit verse length",
            "Explanation length",
            "Records by source (top 20)",
            "Records by top-level source category (top 15)",
            "Most frequent Devanagari tokens (top 25)",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.12,
    )

    for column, key, label in (
        (1, "shloka_length", "Verses"),
        (2, "explanation_length", "Explanations"),
    ):
        histogram = report[key]["histogram"]
        centers = [(item["start"] + item["end"]) / 2 for item in histogram]
        widths = [item["end"] - item["start"] for item in histogram]
        custom_data = [[item["start"], item["end"]] for item in histogram]
        figure.add_trace(
            go.Bar(
                x=centers,
                y=[item["count"] for item in histogram],
                width=widths,
                customdata=custom_data,
                name=label,
                hovertemplate=(
                    "Length range: %{customdata[0]:.1f}–%{customdata[1]:.1f}"
                    "<br>Records: %{y:,}<extra></extra>"
                ),
            ),
            row=1,
            col=column,
        )

    sources = report["source_counts"][:20]
    figure.add_trace(
        go.Bar(
            x=[item["records"] for item in reversed(sources)],
            y=[item["source"] for item in reversed(sources)],
            orientation="h",
            name="Sources",
            hovertemplate="%{y}<br>Records: %{x:,}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    categories = report["source_categories"][:15]
    figure.add_trace(
        go.Bar(
            x=[item["records"] for item in reversed(categories)],
            y=[item["category"] for item in reversed(categories)],
            orientation="h",
            name="Categories",
            hovertemplate="%{y}<br>Records: %{x:,}<extra></extra>",
        ),
        row=2,
        col=2,
    )

    tokens = report["frequent_tokens"][:25]
    figure.add_trace(
        go.Bar(
            x=[item["count"] for item in reversed(tokens)],
            y=[item["token"] for item in reversed(tokens)],
            orientation="h",
            name="Sanskrit tokens",
            hovertemplate="%{y}<br>Occurrences: %{x:,}<extra></extra>",
        ),
        row=3,
        col=1,
    )

    figure.update_xaxes(title_text="Length (Unicode code points)", row=1, col=1)
    figure.update_xaxes(title_text="Length (Unicode code points)", row=1, col=2)
    figure.update_yaxes(title_text="Records", row=1, col=1)
    figure.update_yaxes(title_text="Records", row=1, col=2)
    figure.update_xaxes(title_text="Records", row=2, col=1)
    figure.update_xaxes(title_text="Records", row=2, col=2)
    figure.update_xaxes(title_text="Occurrences", row=3, col=1)
    figure.update_layout(
        title=f"Vāgartha dataset EDA — {report['total_records']:,} records",
        template="plotly_white",
        height=1500,
        showlegend=False,
        margin={"l": 220, "r": 40, "t": 100, "b": 60},
    )
    return figure


def write_dashboard(report: dict[str, Any], output_path: str | Path) -> None:
    """Write a self-contained HTML dashboard that works without internet access."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    create_dashboard_figure(report).write_html(
        path,
        full_html=True,
        include_plotlyjs=True,
    )
