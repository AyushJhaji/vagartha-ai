"""Run Vāgartha exploratory data analysis and generate reports."""

import argparse
import logging

from analytics.eda import analyze_dataset
from analytics.reports import write_reports
from analytics.visualizations import write_dashboard
from vagartha_ai.config import DEFAULT_CONFIG_PATH, load_config, resolve_project_path
from vagartha_ai.data_loader import load_vagartha
from vagartha_ai.logging_config import configure_logging


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze the Vāgartha dataset and create interactive visualizations."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML settings (default: config/settings.yaml).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    logging_config = config.get("logging", {})
    log_file = (
        resolve_project_path(logging_config["file"])
        if logging_config.get("file")
        else None
    )
    configure_logging(logging_config.get("level", "INFO"), log_file)

    dataset_config = config.get("dataset", {})
    dataset_name = dataset_config.get("name", "sarvamai/vagartha")
    split = dataset_config.get("split", "train")
    logger.info("Loading %s split %s for read-only analysis", dataset_name, split)
    dataset = load_vagartha(
        dataset_name=dataset_name,
        split=split,
        cache_dir=dataset_config.get("cache_dir"),
    )

    eda_config = config.get("eda", {})
    report = analyze_dataset(
        dataset,
        batch_size=eda_config.get("batch_size", 1000),
        token_limit=eda_config.get("token_limit", 50),
    )
    report["dataset"] = dataset_name
    report["outputs"] = {
        "Markdown report": str(
            resolve_project_path(
                eda_config.get("markdown_path", "reports/eda_report.md")
            )
        ),
        "JSON report": str(
            resolve_project_path(eda_config.get("json_path", "reports/eda_report.json"))
        ),
        "Interactive dashboard": str(
            resolve_project_path(
                eda_config.get(
                    "dashboard_path",
                    "reports/eda_dashboard.html",
                )
            )
        ),
    }

    dashboard_path = report["outputs"]["Interactive dashboard"]
    markdown_path = report["outputs"]["Markdown report"]
    json_path = report["outputs"]["JSON report"]
    write_dashboard(report, dashboard_path)
    write_reports(report, markdown_path, json_path)
    logger.info(
        "Analyzed %s records; reports saved to %s",
        report["total_records"],
        markdown_path,
    )


if __name__ == "__main__":
    main()
