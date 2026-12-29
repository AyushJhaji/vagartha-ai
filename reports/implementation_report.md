# Vāgartha AI Integration Report

**Date:** 2026-12-27

## Implementation

The Sanskrit Literature Explorer and Sanskrit Knowledge Assistant run from the
same Streamlit entry point, `app.py`. Sidebar navigation is organized into
**Explore**, **Analyze**, and **Search & ask** groups. Pages use the shared
header and Devanāgarī styling in `src/vagartha_app/common.py`.

The assistant reuses the saved FAISS retriever, retrieves up to five records,
and supplies their original explanations to a configurable OpenAI-compatible
chat-completions endpoint. Generated interpretations are displayed separately
from the original explanations. Supporting verses, source labels, record IDs,
and similarity scores are rendered from retrieved metadata, not generated
citations. A configurable similarity threshold prevents LLM calls when the
retrieved records do not meet the minimum.

## Validation results

| Area | Validation |
|---|---|
| Dataset loading and schema | Loader tests verify configured dataset/split arguments and reject missing required columns. |
| Preprocessing and EDA | Token normalization, missing/duplicate counts, distributions, and non-mutation are covered by fixture tests. |
| Search and source filters | Literal search, Sanskrit token search, exact source options, and source-filtered results are tested. |
| Vector retrieval | FAISS build/reload, top results, source filtering, record metadata, recommendations, and artifact-integrity failures are tested. |
| RAG and follow-ups | Tests verify retrieval of five records, context construction, follow-up history, generated response handling, and insufficient-evidence behavior. |
| Record citations | Tests assert the exact dataset source label and record ID survive retrieval and context creation. No chapter or verse reference is synthesized by the application. |
| Dashboard charts | Plotly dashboard test verifies all five expected chart traces. |
| Error handling | Tests cover invalid questions/context/scores, missing credentials, invalid endpoint credentials, HTTP errors, and malformed retrieval results. |
| Imports and packages | Streamlit startup rendered the grouped navigation and Knowledge Assistant route. Python compilation succeeded; Pylance reported no errors in changed Python files. |
| Dependency consistency | `pip check` reports no broken requirements. The project now constrains `huggingface-hub` below version 2 to satisfy `datasets`. |
| Full tests | `python -m unittest discover -s tests -v`: **30 tests passed**. |

The browser smoke test showed the expected notice that the saved FAISS index is
not yet built. No live LLM request was made.

## Performance and operation

- The dataset and analysis results use Streamlit resource/data caches.
- Both Semantic Search and Knowledge Assistant reuse the same cached, verified
  semantic index.
- Embeddings are not regenerated during app startup; the full index is built
  separately and reused.
- Source lists and repeated search/analysis results are cached by their inputs.
- These changes were not benchmarked against a formal latency or memory target.
  A new uncached literal search still scans the configured dataset split.

## Known limitations

- The full 217,959-record FAISS index has not been generated. Until it is built,
  semantic search and RAG answer generation cannot run.
- A provider credential is required for generated answers. Tests use a fake
  client and do not verify a live provider/model response.
- The default similarity threshold (`0.30`) is a heuristic, not a calibrated
  confidence measure. Similarity scores are not probabilities.
- Follow-up history is held in Streamlit session state and is not persisted
  across sessions or server restarts.
- Dataset explanations are model-generated and unreviewed; source labels can be
  inaccurate, and canonical chapter/verse citations are absent. Retrieved
  record IDs identify row positions in the configured split, not canonical
  scholarly references.
- The Sanskrit model evaluation set is small and its Sanskrit queries are
  exact or near-exact lookups; it does not demonstrate broad free-form Sanskrit
  semantic understanding.
- Generated answers may still be incorrect despite retrieval grounding and
  instructions not to invent citations.

## Suggested future improvements

1. Build the production index and measure cold-start, warm retrieval, memory,
   and end-to-end response latency on the target Windows machine.
2. Expand the manually reviewed multilingual evaluation set and calibrate the
   insufficient-evidence threshold against judged queries.
3. Add human-reviewed explanation corrections or trusted source references
   where licensing and scholarship permit.
4. Add retrieval-context size limits and evaluate chunk-level explanation
   retrieval for very long records.
5. Add persistent conversation storage only if a privacy-reviewed retention
   policy is established.
6. Add provider-specific retry/rate-limit handling and an operational health
   view if the app is deployed for multiple users.
