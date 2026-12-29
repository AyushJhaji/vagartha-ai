import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nlp.embeddings import encode_texts, split_passage
from rag.evaluation import _ranked_metrics
from rag.index import build_semantic_index, load_semantic_index


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)


class FakeEmbeddingModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 64

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            normalized = text.casefold()
            if "forest" in normalized or "वन" in normalized:
                vectors.append([1.0, 0.0, 0.0])
            elif "peace" in normalized or "शान्ति" in normalized:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class FakeDataset:
    column_names = ["source", "shloka", "explanation"]
    _fingerprint = "fixture-v1"

    def __init__(self):
        self.rows = [
            {
                "source": "text-a",
                "shloka": "वनं गच्छति।",
                "explanation": "Rama walks to the forest.",
            },
            {
                "source": "text-a",
                "shloka": "वनस्य समीपे।",
                "explanation": "The hermitage is near the forest.",
            },
            {
                "source": "text-b",
                "shloka": "शान्तिम् अधिगच्छति।",
                "explanation": "The seeker attains peace.",
            },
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

    def __getitem__(self, record_id):
        return self.rows[record_id]


class SemanticRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.dataset = FakeDataset()
        self.model = FakeEmbeddingModel()

    def test_embeddings_apply_retrieval_prefixes_and_chunk_long_passages(self):
        encoded_inputs = []

        class RecordingModel(FakeEmbeddingModel):
            def encode(inner_self, texts, **kwargs):
                encoded_inputs.extend(texts)
                return super().encode(texts, **kwargs)

        recording_model = RecordingModel()
        encode_texts(
            "intfloat/multilingual-e5-small",
            ["forest query"],
            role="query",
            embedding_model=recording_model,
        )
        self.assertEqual(encoded_inputs, ["query: forest query"])

        long_text = " ".join(f"token{index}" for index in range(150))
        chunks = split_passage(
            "intfloat/multilingual-e5-small",
            long_text,
            recording_model,
            overlap_tokens=8,
        )
        self.assertGreater(len(chunks), 1)

    def test_build_reload_search_filter_recommend_and_preserve_metadata(self):
        original_rows = [row.copy() for row in self.dataset.rows]
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_dir = Path(temporary_directory) / "index"
            index = build_semantic_index(
                self.dataset,
                "sarvamai/vagartha",
                "train",
                "intfloat/multilingual-e5-small",
                artifact_dir,
                record_batch_size=2,
                embedding_model=self.model,
            )
            self.assertEqual(index.record_count, 3)
            self.assertEqual(index.vector_count, 6)

            with patch(
                "rag.index.encode_texts",
                return_value=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
            ):
                results = index.search("forest", sources=("text-a",), top_k=5)
            self.assertEqual(
                [record["record_id"] for record in results],
                [0, 1],
            )
            self.assertEqual(results[0]["source"], "text-a")
            self.assertEqual(results[0]["shloka"], self.dataset.rows[0]["shloka"])
            self.assertEqual(results[0]["similarity"], 1.0)

            recommendations = index.recommend_similar(0, top_k=5)
            self.assertNotIn(0, [record["record_id"] for record in recommendations])
            self.assertEqual(recommendations[0]["record_id"], 1)

            reloaded = load_semantic_index(
                artifact_dir,
                expected_model="intfloat/multilingual-e5-small",
            )
            self.assertEqual(reloaded.sources, ("text-a", "text-b"))
            self.assertEqual(self.dataset.rows, original_rows)

    def test_rejects_tampered_artifacts_and_invalid_queries(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_dir = Path(temporary_directory) / "index"
            index = build_semantic_index(
                self.dataset,
                "sarvamai/vagartha",
                "train",
                "intfloat/multilingual-e5-small",
                artifact_dir,
                embedding_model=self.model,
            )
            with patch(
                "rag.index.encode_texts",
                return_value=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
            ):
                with self.assertRaises(ValueError):
                    index.search("  ")
                with self.assertRaises(ValueError):
                    index.search("forest", top_k=6)

            index_path = artifact_dir / "index.faiss"
            with index_path.open("ab") as file:
                file.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_semantic_index(artifact_dir)

    def test_ranking_metrics_report_rank_and_recall(self):
        metrics = _ranked_metrics([10, 12, 14], {12, 14})
        self.assertEqual(metrics["hit_at_1"], 0.0)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr_at_5"], 0.5)


if __name__ == "__main__":
    unittest.main()
