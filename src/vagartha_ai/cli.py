"""Command-line entry point for inspecting the Vāgartha dataset."""

import argparse
import logging

from vagartha_ai.config import DEFAULT_CONFIG_PATH, load_config, resolve_project_path
from vagartha_ai.data_loader import load_vagartha
from vagartha_ai.logging_config import configure_logging
from vagartha_ai.quality_report import inspect_dataset, write_reports


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and audit the Vāgartha dataset.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML settings (default: config/settings.yaml).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    logging_config = config.get("logging", {})
    log_file = resolve_project_path(logging_config["file"]) if logging_config.get("file") else None
    configure_logging(logging_config.get("level", "INFO"), log_file)

    dataset_config = config.get("dataset", {})
    dataset_name = dataset_config.get("name", "sarvamai/vagartha")
    split = dataset_config.get("split", "train")
    cache_dir = dataset_config.get("cache_dir")

    logger.info("Loading %s split %s", dataset_name, split)
    dataset = load_vagartha(dataset_name, split, cache_dir)
    audit_config = config.get("audit", {})
    report = inspect_dataset(
        dataset,
        batch_size=audit_config.get("batch_size", 1000),
        sample_size=audit_config.get("sample_size", 3),
        dataset_name=dataset_name,
    )

    markdown_path = resolve_project_path(
        audit_config.get("report_path", "reports/data_quality_report.md")
    )
    json_path = resolve_project_path(
        audit_config.get("json_path", "reports/data_quality_report.json")
    )
    write_reports(report, markdown_path, json_path)
    logger.info("Inspected %s rows; report saved to %s", report["scanned_rows"], markdown_path)


if __name__ == "__main__":
    main()
