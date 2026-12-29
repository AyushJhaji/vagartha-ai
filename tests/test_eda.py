import unittest

from analytics.eda import analyze_dataset, tokenize_sanskrit
from analytics.reports import render_markdown_report
from analytics.visualizations import create_dashboard_figure


class FakeDataset:
    column_names = ["source", "shloka", "explanation"]
    split = "train"
    info = None

    def __init__(self):
        self.rows = [
            {"source": "text-a", "shloka": "रामः सीता च।", "explanation": "word meaning"},
            {"source": "text-a", "shloka": "रामः सीता च।", "explanation": "word meaning"},
            {"source": "text-b/sub", "shloka": "सीता रामं", "explanation": "  "},
            {"source": None, "shloka": None, "explanation": "word"},
        ]

    def __len__(self):
        return len(self.rows)

    def iter(self, batch_size):
        for start in range(0, len(self.rows), batch_size):
            batch = self.rows[start : start + batch_size]
            yield {
                column: [row[column] for row in batch]
                for column in self.column_names
            }


class TokenizeSanskritTests(unittest.TestCase):
    def test_splits_punctuation_and_excludes_devanagari_numerals(self):
        self.assertEqual(
            tokenize_sanskrit("रामः, सीता॥ १२"),
            ["रामः", "सीता"],
        )

    def test_normalizes_combining_marks(self):
        self.assertEqual(tokenize_sanskrit("क़"), tokenize_sanskrit("क़"))


class AnalyzeDatasetTests(unittest.TestCase):
    def test_calculates_metrics_without_mutating_input(self):
        dataset = FakeDataset()
        original_rows = [row.copy() for row in dataset.rows]

        report = analyze_dataset(dataset, batch_size=2, token_limit=10)

        self.assertEqual(report["total_records"], 4)
        self.assertEqual(report["unique_sources"], 2)
        self.assertEqual(report["duplicate_records"], 1)
        self.assertEqual(report["duplicate_groups"], 1)
        self.assertEqual(report["missing_values"]["source"]["null"], 1)
        self.assertEqual(report["missing_values"]["explanation"]["blank"], 1)
        self.assertEqual(sum(row["records"] for row in report["source_counts"]), 4)
        self.assertEqual(sum(row["records"] for row in report["source_categories"]), 4)
        self.assertEqual(sum(row["count"] for row in report["shloka_length"]["histogram"]), 3)
        self.assertEqual(dataset.rows, original_rows)
        self.assertEqual(
            report["frequent_tokens"][0],
            {"token": "सीता", "count": 3},
        )

    def test_rejects_invalid_batch_or_token_limit(self):
        with self.assertRaises(ValueError):
            analyze_dataset(FakeDataset(), batch_size=0)
        with self.assertRaises(ValueError):
            analyze_dataset(FakeDataset(), token_limit=0)

    def test_report_and_dashboard_cover_eda_outputs(self):
        report = analyze_dataset(FakeDataset(), token_limit=5)

        markdown = render_markdown_report(report)
        figure = create_dashboard_figure(report)

        self.assertIn("Source-wise record counts", markdown)
        self.assertIn("Most frequent Sanskrit tokens", markdown)
        self.assertIn("## Findings", markdown)
        self.assertEqual(len(figure.data), 5)


if __name__ == "__main__":
    unittest.main()
