import unittest
from unittest.mock import patch

from vagartha_ai.data_loader import EXPECTED_COLUMNS, load_vagartha


class FakeDataset:
    def __init__(self, column_names):
        self.column_names = column_names


class LoadVagarthaTests(unittest.TestCase):
    @patch("vagartha_ai.data_loader.load_dataset")
    def test_loads_configured_dataset_and_split(self, load_dataset):
        dataset = FakeDataset(list(EXPECTED_COLUMNS))
        load_dataset.return_value = dataset

        result = load_vagartha("example/dataset", "validation", "cache")

        self.assertIs(result, dataset)
        load_dataset.assert_called_once_with(
            "example/dataset",
            split="validation",
            cache_dir="cache",
        )

    @patch("vagartha_ai.data_loader.load_dataset")
    def test_rejects_dataset_without_required_columns(self, load_dataset):
        load_dataset.return_value = FakeDataset(["source", "text"])

        with self.assertRaisesRegex(ValueError, "explanation, shloka"):
            load_vagartha()


if __name__ == "__main__":
    unittest.main()
