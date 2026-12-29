import unittest

from analytics.explorer import (
    compare_sources,
    cluster_embeddings,
    explore_terms,
    get_sources,
    sample_records,
    search_records,
    search_sanskrit_token,
    token_frequencies,
)


class FakeDataset:
    column_names = ["source", "shloka", "explanation"]
    split = "train"
    info = None

    def __init__(self):
        self.rows = [
            {
                "source": "text-a",
                "shloka": "रामः सीता च।",
                "explanation": "Dharma means duty.",
            },
            {
                "source": "text-a",
                "shloka": "धर्मो रक्षति रक्षितः।",
                "explanation": "Dharma protects those who protect it.",
            },
            {
                "source": "text-b/path",
                "shloka": "रामः वनं गच्छति।",
                "explanation": "Rama goes to the forest.",
            },
        ]

    def iter(self, batch_size):
        for start in range(0, len(self.rows), batch_size):
            batch = self.rows[start : start + batch_size]
            yield {
                column: [row[column] for row in batch]
                for column in self.column_names
            }


class ExplorerTests(unittest.TestCase):
    def setUp(self):
        self.dataset = FakeDataset()

    def test_source_options_are_actual_labels_and_search_filters_by_source(self):
        self.assertEqual(get_sources(self.dataset), ["text-a", "text-b/path"])

        result = search_records(
            self.dataset,
            query="DHARMA",
            sources=["text-a"],
            fields=("explanation",),
        )

        self.assertEqual(result["total_matches"], 2)
        self.assertTrue(all(row["source"] == "text-a" for row in result["records"]))

    def test_literal_term_and_exact_sanskrit_token_search(self):
        concepts = explore_terms(self.dataset, ["dharma", "रामः"], record_limit=10)
        token_matches = search_sanskrit_token(self.dataset, "रामः")

        self.assertEqual(
            [item["matching_records"] for item in concepts["terms"]],
            [2, 2],
        )
        self.assertEqual(token_matches["total_matches"], 2)
        self.assertEqual(token_frequencies(self.dataset, limit=1)[0]["token"], "रामः")

    def test_sampling_and_source_comparison_use_actual_rows(self):
        original_rows = [row.copy() for row in self.dataset.rows]
        sample = sample_records(self.dataset, ["text-a"], sample_size=1, seed=7)
        comparison = compare_sources(self.dataset, ["text-a", "text-b/path"])

        self.assertEqual(len(sample), 1)
        self.assertEqual(sample_records(self.dataset, ["text-a"], 1, 7), sample)
        self.assertEqual([item["records"] for item in comparison], [2, 1])
        self.assertEqual(self.dataset.rows, original_rows)
        self.assertEqual(compare_sources(self.dataset, []), [])

    def test_clusters_embeddings_with_numeric_ids_and_pca_coordinates(self):
        records = [
            {"source": "text-a", "shloka": "श्लोक 1"},
            {"source": "text-a", "shloka": "श्लोक 2"},
            {"source": "text-b/path", "shloka": "पद्य 1"},
            {"source": "text-b/path", "shloka": "पद्य 2"},
        ]
        result = cluster_embeddings(
            records,
            [[0.0, 0.1], [0.1, 0.0], [5.0, 5.1], [5.1, 5.0]],
            cluster_count=2,
        )

        self.assertEqual(sum(item["records"] for item in result["clusters"]), 4)
        self.assertEqual({row["cluster"] for row in result["records"]}, {0, 1})
        self.assertTrue(all(isinstance(row["x"], float) for row in result["records"]))

    def test_empty_or_invalid_queries_are_reported(self):
        with self.assertRaises(ValueError):
            explore_terms(self.dataset, [])
        with self.assertRaises(ValueError):
            search_sanskrit_token(self.dataset, "रामः।")


if __name__ == "__main__":
    unittest.main()
