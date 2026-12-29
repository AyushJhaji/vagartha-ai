import json
import unittest

from vagartha_ai.quality_report import inspect_dataset, render_markdown


class FakeDataset:
    column_names = ["source", "shloka", "explanation"]
    features = {
        "source": "Value(dtype='string')",
        "shloka": "Value(dtype='string')",
        "explanation": "Value(dtype='string')",
    }
    split = "train"
    info = None

    def __init__(self):
        self.rows = [
            {"source": "text-a", "shloka": "श्लोक", "explanation": "meaning"},
            {"source": "text-a", "shloka": " ", "explanation": None},
            {"source": "text-b", "shloka": "पद्य", "explanation": "meaning"},
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def iter(self, batch_size):
        for start in range(0, len(self.rows), batch_size):
            batch = self.rows[start : start + batch_size]
            yield {
                column: [row[column] for row in batch]
                for column in self.column_names
            }


class InspectDatasetTests(unittest.TestCase):
    def test_counts_missing_values_sources_and_samples(self):
        report = inspect_dataset(
            FakeDataset(),
            batch_size=2,
            sample_size=2,
            dataset_name="sarvamai/vagartha",
        )

        self.assertEqual(report["dataset"], "sarvamai/vagartha")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["scanned_rows"], 3)
        self.assertEqual(report["missing_values"]["shloka"]["blank"], 1)
        self.assertEqual(report["missing_values"]["explanation"]["null"], 1)
        self.assertEqual(
            report["source_distribution"],
            [{"source": "text-a", "rows": 2}, {"source": "text-b", "rows": 1}],
        )
        self.assertEqual(len(report["samples"]), 2)
        json.dumps(report, ensure_ascii=False)

    def test_rejects_non_positive_batch_size(self):
        with self.assertRaises(ValueError):
            inspect_dataset(FakeDataset(), batch_size=0)

    def test_markdown_includes_audit_sections(self):
        markdown = render_markdown(inspect_dataset(FakeDataset()))

        self.assertIn("## Schema", markdown)
        self.assertIn("## Missing values", markdown)
        self.assertIn("## Source distribution", markdown)
        self.assertIn("## Sample records", markdown)


if __name__ == "__main__":
    unittest.main()
