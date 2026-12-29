# Vāgartha AI

The project loads and analyzes the [`sarvamai/vagartha`](https://huggingface.co/datasets/sarvamai/vagartha) dataset and provides one integrated Streamlit application for literature exploration, semantic retrieval, and an evidence-grounded Sanskrit Knowledge Assistant. It includes a Hugging Face Datasets loader, quality audit, reusable EDA, interactive Plotly visualizations, and a persistent FAISS vector index.

The assistant uses retrieved dataset explanations as context for generated interpretations. Dataset explanations and source metadata may be imperfect; the application is an exploratory research aid, not scholarly verification.

## Project layout

```text
config/
  settings.yaml
app.py
reports/
  data_quality_report.md
  eda_report.md
  eda_report.json
  eda_dashboard.html
  implementation_report.md
src/
  analytics/
    eda.py
    explorer.py
    reports.py
    visualizations.py
  nlp/
    embeddings.py
  rag/
    assistant.py
    cli.py
    evaluation.py
    index.py
  vagartha_app/
    common.py
    pages/
      overview.py
      source_explorer.py
      text_analytics.py
      concept_explorer.py
      semantic_clustering.py
      semantic_search.py
      knowledge_assistant.py
      comparative_literature.py
  vagartha_ai/
    cli.py
    config.py
    data_loader.py
    logging_config.py
    quality_report.py
tests/
  test_eda.py
  test_quality_report.py
  test_rag.py
  test_rag_assistant.py
evaluation/
  retrieval_test_set.yaml
scripts/
  evaluate_retrieval.py
requirements.txt
pyproject.toml
```

## Requirements and Windows installation

- Windows 10/11
- Python 3.10 or later; Python 3.12 (64-bit) is recommended
- Internet connection for the initial dataset, embedding model, and optional LLM provider access

The dataset is about 562 MB in Parquet format. Allow additional disk space for the Hugging Face cache; its published in-memory size is about 1 GB.

### Create the environment

Open PowerShell in the project root. If Python is not installed, install Python 3.12 (64-bit) from [python.org](https://www.python.org/downloads/windows/) and select **Add python.exe to PATH**. Reopen PowerShell after installation and check:

```powershell
py -3.12 --version
```

Create and activate a project virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow scripts for this terminal session only, then activate:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install the project and its dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

`pip check` should report no broken dependency requirements. Run the tests from the activated environment:

```powershell
python -m unittest discover -s tests -v
```

To start the integrated Explorer and Knowledge Assistant:

```powershell
streamlit run app.py
```

Streamlit opens the Overview Dashboard. The sidebar groups pages under **Explore**, **Analyze**, and **Search & ask**. The first application run downloads/caches the dataset; the Explorer can be used without an LLM credential or a built semantic index.

To exit the environment, run `deactivate`. If Python or Streamlit commands are not found, reopen PowerShell, activate `.venv` again, and rerun them.

## Load and audit the dataset

From the project root with the virtual environment activated:

```powershell
python -m vagartha_ai.cli
```

On the first run, Hugging Face downloads and caches the `train` split. The command scans rows in batches and writes:

- `reports/data_quality_report.md` — readable schema, missing-value counts, per-source distribution, and samples
- `reports/data_quality_report.json` — the same audit data in machine-readable form
- `logs/vagartha_ai.log` — run progress and errors

Edit `config/settings.yaml` to change the split, cache directory, batch size, sample size, output paths, or log level. Relative paths are resolved from the project root.

To load the dataset from Python:

```python
from vagartha_ai.data_loader import load_vagartha

dataset = load_vagartha()
print(dataset.features)
print(dataset[0])
```

The loader downloads/caches the full split locally on first use. Expect about 562 MB of dataset download and about 1 GB reported in-memory size. Analysis reads batches from the loaded dataset and does not change or rewrite its records.

## Phase 2: exploratory data analysis

With the virtual environment activated and project installed, run this from the project root:

```powershell
python -m analytics
```

The command calculates:

- Record total and unique source count
- Null and blank values in every column
- Exact duplicate full rows (repeated occurrences, plus duplicate-group count)
- Sanskrit verse and English explanation character-length summaries, percentiles, and histograms
- Record counts for every source and top-level source category
- Most frequent Devanāgarī tokens found in the `shloka` field

It creates:

- `reports/eda_report.md` — readable results, all source counts, frequent tokens, and method notes
- `reports/eda_report.json` — full machine-readable results and summary distributions
- `reports/eda_dashboard.html` — self-contained, interactive Plotly charts for verse length, explanation length, sources, source categories, and Sanskrit tokens

Open the dashboard from PowerShell with:

```powershell
Invoke-Item .\reports\eda_dashboard.html
```

The analysis settings (batch size, number of tokens, and report paths) are in `config/settings.yaml`. Relative paths are resolved from the project root.

For reuse in Python:

```python
from analytics.eda import analyze_dataset
from vagartha_ai.data_loader import load_vagartha

dataset = load_vagartha()
eda_results = analyze_dataset(dataset)
print(eda_results["total_records"])
```

Tokenization NFC-normalizes text and counts runs of Devanāgarī letters and combining marks, excluding punctuation, whitespace, and digits. Character lengths use Python Unicode code points, not bytes or visual grapheme clusters. A source category is its first slash-delimited path segment; flat source labels remain their own category.

## Sanskrit Literature Explorer

The single integrated app loads the configured dataset into a read-only Streamlit resource cache. Its pages are:

1. **Overview Dashboard** — corpus metrics, source-label distribution, text-length charts, token summary, and record search.
2. **Source Explorer** — filter on exact `source` values, search `shloka`/`explanation`, and inspect records.
3. **Sanskrit Text Analytics** — Devanāgarī token frequencies and exact-token record search.
4. **Philosophical Concept Explorer** — literal search for user-entered terms in `shloka` and `explanation`. The dataset has no concept annotations, so results are not presented as verified concepts.
5. **Semantic Clustering** — sentence-embedding/K-means clusters over a deterministic sample of English `explanation` text. Numeric cluster IDs are generated by the analysis and are not source labels. The pretrained `sentence-transformers/all-MiniLM-L6-v2` model downloads on first use and then runs locally.
6. **Semantic Search** — search saved verse and explanation embeddings in English or Sanskrit, filter exact source labels, view cosine scores, and recommend similar verses by record ID.
7. **Knowledge Assistant** — ask follow-up questions answered from retrieved verses and original dataset explanations, with source labels and record IDs shown separately from generated interpretations.
8. **Comparative Literature Explorer** — compare counts, text lengths, tokens, and records across selected source labels.

All source filters use the exact values from the dataset's `source` column; no source categories are fabricated. Analysis code lives in `src/analytics/`; Streamlit rendering is in `src/vagartha_app/`. Devanāgarī is preserved as Unicode and the UI requests Windows' Nirmala UI font, with Noto Sans Devanagari and browser sans-serif fallbacks.

## Semantic search and model evaluation

The semantic index embeds `shloka` and `explanation` separately. Long explanations are split into overlapping model-sized chunks; the full original verse, explanation, source label, and zero-based dataset row ID are stored in the local metadata database. Vāgartha has no native record-ID column, so the row's position in the configured split is its stable `record_id`.

Before choosing a production model, run the reviewed comparison from the project root:

```powershell
python scripts\evaluate_retrieval.py
```

The script compares multilingual E5-small, LaBSE, and multilingual MiniLM on the small, manually reviewed candidate pool in `evaluation/retrieval_test_set.yaml`. It reports Hit@1, Recall@5, MRR@5, and nDCG@5 overall and separately for English and Sanskrit, saving results to `reports/retrieval_model_evaluation.md` and `.json`. The Sanskrit queries are exact or near-exact verse lookups; their results do not establish free-form Sanskrit semantic competence. This small set is comparative evidence, not a representative corpus benchmark.

On this reviewed set, `intfloat/multilingual-e5-small` achieved Hit@1, Recall@5, MRR@5, and nDCG@5 of **1.000** overall and in both language groups. LaBSE scored **0.917** overall Hit@1 (0.800 for Sanskrit); multilingual MiniLM scored **0.833** overall Hit@1 (0.600 for Sanskrit). E5-small is selected in `config/settings.yaml`; it tied or led on these measures while using 384-dimensional vectors. These results are limited by the small candidate pool and exact/near-exact Sanskrit cases.

Build the full index once:

```powershell
python -m rag.cli
```

The first build downloads the selected model if needed, embeds the configured dataset, and writes model- and dataset-specific artifacts under `data/semantic_search/` (ignored by Git). The builder safely reuses a complete matching index on later runs and does not overwrite a corrupt or mismatched index. `manifest.json` checksums, a FAISS index, fixed-width numeric mappings, and a read-only SQLite metadata database are used; no pickle deserialization is used. Streamlit verifies and reloads the saved index and does not regenerate corpus embeddings at startup. The first full build can take substantial time and disk space on CPU.

`faiss-cpu` and Sentence Transformers are installed from `requirements.txt`. Index results are the top five unique records, ranked by the best cosine similarity across their verse and explanation chunks; source filters use exact dataset labels. Similar-verse recommendations compare against a record's verse embedding and exclude that input record.

## Sanskrit Knowledge Assistant (RAG)

The Knowledge Assistant uses the saved FAISS index; it does not rebuild embeddings when Streamlit starts. Build the full index once as described above, then configure an OpenAI-compatible chat-completions provider. The default endpoint and model are in `config/settings.yaml`; override them with environment variables as needed. API credentials are read only from the environment and must not be added to YAML or committed files.

In PowerShell, set the credential in the same terminal before launching the app:

```powershell
$env:VAGARTHA_LLM_API_KEY = "<your-api-key>"
streamlit run app.py
```

For another OpenAI-compatible service, set its base URL (including a version prefix such as `/v1`) and model name:

```powershell
$env:VAGARTHA_LLM_BASE_URL = "https://your-provider.example/v1"
$env:VAGARTHA_LLM_MODEL = "your-chat-model"
$env:VAGARTHA_LLM_TIMEOUT_SECONDS = "60"
```

`OPENAI_API_KEY` is also accepted when using the default OpenAI endpoint. Environment variables take precedence over `config/settings.yaml`. The assistant retrieves up to five records and only sends records meeting the configurable `assistant.minimum_similarity` threshold to the LLM. If none meet that threshold, it acknowledges insufficient evidence without calling the LLM. Follow-up turns use recent conversation context and retrieve evidence again.

The generated answer is labeled as an AI-generated interpretation. Supporting Sanskrit verses, exact source labels, record IDs, similarity scores, and original dataset explanations are displayed separately from that answer. The model is instructed not to invent citations or chapter/verse references; the interface shows only source metadata returned by the saved index. Explanations in this dataset may be imperfect, so generated answers are not scholarly verification.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

The tests use small in-memory fixtures and do not download the dataset, embedding models, or call an LLM provider. Assistant generation tests use a fake chat client.

The final integration, validation results, known limitations, and suggested next steps are summarized in [`reports/implementation_report.md`](reports/implementation_report.md).

## Dataset findings

The full local scan completed against the live `train` split: **217,959 rows**, three string columns (`source`, `shloka`, `explanation`), **530** distinct source labels, and **zero null or blank values** in each column. [`reports/data_quality_report.md`](reports/data_quality_report.md) contains exact per-source counts and complete sample records.

The dataset card also publishes 18 aggregate category counts. Those are publisher-reported summaries and differ slightly from the live full-split source count in at least one category; the report generated here uses exact counts measured directly from each source label.

The Phase 2 scan found **0 exact duplicate rows** and **0 missing values**. Verse length has a median of **85** Unicode code points (mean **91.32**); explanation length has a median of **3,972** (mean **4,040.52**). The largest first-level categories are Mahābhārata (**73,396; 33.67%**) and Purāṇa (**70,795; 32.48%**). The most frequent surface token is **च** (**61,220** occurrences); token counts are un-lemmatized and include common particles. See [`reports/eda_report.md`](reports/eda_report.md) for all detailed distributions and results.

## Dataset cautions

The dataset card states that English explanations were model-generated and not human-reviewed, that source labels can be inaccurate, and that canonical verse-level citations are not included. Treat the explanations and source labels as useful metadata rather than authoritative scholarship. Review the [dataset card](https://huggingface.co/datasets/sarvamai/vagartha) and its CC BY 4.0 terms before redistributing data.
