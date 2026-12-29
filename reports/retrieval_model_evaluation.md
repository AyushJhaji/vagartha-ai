# Semantic Retrieval Model Evaluation

This small, manually reviewed candidate pool is a model-selection check, not a
statistically representative benchmark of the entire corpus.

- Candidate records: 12
- Queries: 12
- Configured final model: `intfloat/multilingual-e5-small`
- Relevance judgments: reviewed record IDs in `evaluation/retrieval_test_set.yaml`
- Ranking unit: unique record; the best verse/explanation chunk score is used.

| Model | Dimensions | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Configured |
|---|---:|---:|---:|---:|---:|:---:|
| `intfloat/multilingual-e5-small` | 384 | 1.000 | 1.000 | 1.000 | 1.000 | yes |
| `sentence-transformers/LaBSE` | 768 | 0.917 | 1.000 | 0.958 | 0.969 |  |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 0.833 | 0.917 | 0.854 | 0.869 |  |

## Language-specific metrics

### `intfloat/multilingual-e5-small`

- English: Hit@1 1.000, Recall@5 1.000, MRR@5 1.000, nDCG@5 1.000
- Sanskrit: Hit@1 1.000, Recall@5 1.000, MRR@5 1.000, nDCG@5 1.000

### `sentence-transformers/LaBSE`

- English: Hit@1 1.000, Recall@5 1.000, MRR@5 1.000, nDCG@5 1.000
- Sanskrit: Hit@1 0.800, Recall@5 1.000, MRR@5 0.900, nDCG@5 0.926

### `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

- English: Hit@1 1.000, Recall@5 1.000, MRR@5 1.000, nDCG@5 1.000
- Sanskrit: Hit@1 0.600, Recall@5 0.800, MRR@5 0.650, nDCG@5 0.686

## Interpretation

The set is intentionally small and hand-reviewed. Scores should be read as
comparative evidence for this corpus, not proof of broad Sanskrit coverage.
The Sanskrit cases include exact or near-exact verse lookups; assess their
results separately from English semantic paraphrase queries.
