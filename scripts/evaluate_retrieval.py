"""Evaluate multilingual embedding models on the reviewed Vāgartha test set."""

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from rag.evaluation import evaluate_retrieval_models
from vagartha_ai.config import PROJECT_ROOT, load_config
from vagartha_ai.data_loader import load_vagartha


TEST_SET_PATH = PROJECT_ROOT / "evaluation" / "retrieval_test_set.yaml"
REPORT_JSON_PATH = PROJECT_ROOT / "reports" / "retrieval_model_evaluation.json"
REPORT_MARKDOWN_PATH = PROJECT_ROOT / "reports" / "retrieval_model_evaluation.md"


def _render_markdown(report: dict[str, Any], configured_model: str) -> str:
    lines = [
        "# Semantic Retrieval Model Evaluation",
        "",
        "This small, manually reviewed candidate pool is a model-selection check, not a",
        "statistically representative benchmark of the entire corpus.",
        "",
        f"- Candidate records: {len(report['candidate_record_ids'])}",
        f"- Queries: {report['query_count']}",
        f"- Configured final model: `{configured_model}`",
        "- Relevance judgments: reviewed record IDs in `evaluation/retrieval_test_set.yaml`",
        "- Ranking unit: unique record; the best verse/explanation chunk score is used.",
        "",
        "| Model | Dimensions | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Configured |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for result in report["models"]:
        metrics = result["overall"]
        configured = "yes" if result["model"] == configured_model else ""
        lines.append(
            f"| `{result['model']}` | {result['embedding_dimension']} "
            f"| {metrics['hit_at_1']:.3f} | {metrics['recall_at_5']:.3f} "
            f"| {metrics['mrr_at_5']:.3f} | {metrics['ndcg_at_5']:.3f} "
            f"| {configured} |"
        )
    lines.extend(["", "## Language-specific metrics", ""])
    for result in report["models"]:
        lines.extend([f"### `{result['model']}`", ""])
        for language, metrics in result["by_language"].items():
            label = {"en": "English", "sa": "Sanskrit"}[language]
            lines.append(
                f"- {label}: Hit@1 {metrics['hit_at_1']:.3f}, "
                f"Recall@5 {metrics['recall_at_5']:.3f}, "
                f"MRR@5 {metrics['mrr_at_5']:.3f}, "
                f"nDCG@5 {metrics['ndcg_at_5']:.3f}"
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "The set is intentionally small and hand-reviewed. Scores should be read as",
            "comparative evidence for this corpus, not proof of broad Sanskrit coverage.",
            "The Sanskrit cases include exact or near-exact verse lookups; assess their",
            "results separately from English semantic paraphrase queries.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-set",
        type=Path,
        default=TEST_SET_PATH,
        help="YAML file containing reviewed candidate record IDs and queries.",
    )
    arguments = parser.parse_args()

    test_set = yaml.safe_load(arguments.test_set.read_text(encoding="utf-8"))
    if not isinstance(test_set, dict):
        raise ValueError("The retrieval test set must be a YAML mapping.")
    settings = load_config()
    dataset_settings = settings.get("dataset", {})
    dataset = load_vagartha(
        dataset_settings.get("name", "sarvamai/vagartha"),
        dataset_settings.get("split", "train"),
        dataset_settings.get("cache_dir"),
    )
    report = evaluate_retrieval_models(
        dataset,
        test_set["candidate_record_ids"],
        test_set["queries"],
    )
    report.update(
        {
            "dataset": dataset_settings.get("name", "sarvamai/vagartha"),
            "split": dataset_settings.get("split", "train"),
            "test_set": arguments.test_set.resolve().relative_to(PROJECT_ROOT).as_posix(),
            "manual_review_note": test_set.get("manual_review_note", ""),
            "configured_model": settings.get("rag", {}).get("embedding_model", ""),
        }
    )
    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_MARKDOWN_PATH.write_text(
        _render_markdown(report, report["configured_model"]),
        encoding="utf-8",
    )
    print(_render_markdown(report, report["configured_model"]))
    print("\nJSON report: reports/retrieval_model_evaluation.json")
    print("Markdown report: reports/retrieval_model_evaluation.md")


if __name__ == "__main__":
    main()
