# Hybrid RAG Lab

[![CI](https://github.com/HarshaVardhan017/Hybrid-RAG-main/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshaVardhan017/Hybrid-RAG-main/actions/workflows/ci.yml)

A production-quality Hybrid Retrieval-Augmented Generation (RAG) system using a modular architecture. This system allows you to build a powerful knowledge base from PDFs, raw text, and web URLs, and query it using a combination of lexical (BM25) and semantic (FAISS vector) search, followed by cross-encoder reranking and Google Gemini 3.8 Flash generation.

## Features

- **Multi-Modal Ingestion**: Upload PDFs, paste raw text, or input blog URLs. The system automatically extracts, cleans, and chunks the content. Chunks are measured in the embedding model's tokens (200, with up to 40 of overlap) so that they are not silently truncated, and chunks without any letters, digits or underscores are skipped.
- **Hybrid Retrieval Strategy**: 
  - **Lexical Search (BM25)**: Keyword matching that ignores case and punctuation.
  - **Semantic Vector Search (FAISS)**: Deep contextual embedding matching using `sentence-transformers/all-MiniLM-L6-v2`.
- **Intelligent Fusion**:
  - **Reciprocal Rank Fusion (RRF)**: A state-of-the-art technique for mathematically combining rankings without score tuning.
  - **Weighted Fusion Mode**: Adjust the "Alpha" slider to dynamically shift the weight between lexical and semantic focus.
- **Cross-Encoder Reranking**: Re-scores up to 20 fused candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` and keeps the best 5.
- **Visualizer Table**: Gain perfect insight into *why* chunks were generation candidates, seeing exact score breakdowns for BM25, FAISS, RRF, and the Reranker entirely natively in the UI.
- **Secure Gemini Generation**: Connects to `gemini-3.8-flash` for answer generation with strict prompting parameters to minimize hallucination. The API key is entered at runtime and never saved to disk.

## Pipeline Modes

The web UI and evaluation scripts share one query path, `run_pipeline()` in `rag_hybrid/pipeline.py`. Every retrieval mode sends at most 5 chunks to Gemini.

| Mode | What it does |
|---|---|
| `llm_only` | No retrieval. Gemini answers from its own knowledge. |
| `bm25` | Lexical search only |
| `dense` | Vector search only |
| `hybrid_rrf` | Both searches, combined with RRF, no reranking |
| `hybrid_weighted` | Both searches, combined by weighted score, no reranking |
| `hybrid_rerank` (default) | Both searches, fusion (RRF or weighted), then cross-encoder reranking |

## Local Generator Backend

Choose **Local** under "Generator Backend" (or pass `backend="local"`) to answer with `Qwen/Qwen2.5-1.5B-Instruct` instead of Gemini. No API key is needed, and it gets the same prompt and chunks as Gemini.

- The first run downloads the model. After that, set `HF_HUB_OFFLINE=1` to run without a network.
- Decoding is greedy, so runs on the same machine are repeatable. To pin the weights, set `LOCAL_MODEL_REVISION` in `config.py` to a commit hash.
- It uses the GPU if there is one, and falls back to CPU if the model does not fit. If a 4 GB GPU runs out of memory while answering or gives garbled text, set `LOCAL_DEVICE = "cpu"`.
- Compare backends on the same hardware, and report which device you used.

## Groundedness Check

`cross-encoder/nli-deberta-v3-small` compares each sentence of the answer with the retrieved chunks:

- **Entailed**: at least one chunk supports the sentence.
- **Neutral**: the chunks neither support nor contradict it.
- **Contradicted**: the most closely related chunk says otherwise.

It is a model's judgment, not proof. A claim that needs two chunks together can show as Neutral, and so can statements such as "the context does not say".

## Evaluating on HotpotQA

[HotpotQA](https://hotpotqa.github.io/) (CC BY-SA 4.0) has multi-step questions with labelled evidence. `eval.py` samples 200 validation questions from the distractor setting, puts all their paragraphs into one index and runs every mode.

```bash
python -m rag_hybrid.eval --output results/retrieval --retrieval-only
python -m rag_hybrid.eval --output results/local --backend local
python -m rag_hybrid.eval --output results/grounding --backend local --verify
```

| Metric | Meaning |
|---|---|
| `recall@5` | Share of the needed paragraphs among the chunks sent to the generator |
| `full_support@5` | Share of questions with every needed paragraph retrieved |
| `answer_em`, `answer_f1` | Exact match and word F1, scored as the official script does. A short-answer prompt is used |
| `grounded` | With `--verify`: share of answer sentences marked Entailed. Cited answers are used, so EM and F1 are not reported |

- Rerun the same command to resume. On Colab, point `--output` at Google Drive.
- Failed generations are counted under `errors` and left out of the answer scores. Do not compare modes that have many errors.
- For Gemini, set `GOOGLE_API_KEY` and use `--delay` to stay within your rate limit. The default run makes 1,200 calls.
- The pooled index makes this harder than the official setting, so do not compare the scores with published ones.
- A model may already know some of these Wikipedia facts, so read `llm_only` with that in mind.

## Fine-Tuning the Bi-Encoder

Build about 300 triplets from the HotpotQA training split (the evaluation uses the validation split):

```bash
python -m rag_hybrid.make_triplets --output triplets.jsonl
```

Or write your own, one JSON object per line, using chunks as the app produces them:

```json
{"query": "What does RRF combine?", "positive": "<chunk that answers it>", "negative": "<similar chunk that does not>"}
```

```bash
pip install -r requirements-finetune.txt
python -m rag_hybrid.finetune --data triplets.jsonl --output models/minilm-finetuned
```

The script holds out 20% of the triplets, keeping each query and positive chunk on one side. It prints zero-shot and fine-tuned recall@1, recall@5, MRR@10 and triplet accuracy, and saves them to `comparison.json`. With so few examples, treat small differences as noise.

To use the fine-tuned model in the app or in eval scripts, start them with `EMBEDDING_MODEL_NAME=models/minilm-finetuned`.

## Benchmark Results

Measured on Google Colab (T4 GPU) on the pooled HotpotQA distractor validation split (`seed=42`, `CHUNK_SIZE=200`, `CHUNK_OVERLAP=40`, `TOP_K=20→5`). Both `eval.py` and `finetune.py` auto-export Markdown tables (`summary.md`, `comparison.md`) alongside JSON reports.

### 1. End-to-End HotpotQA Pooled Ablation (200 questions, `Qwen/Qwen2.5-1.5B-Instruct`)

| mode | questions | errors | recall@5 | full_support@5 | answer_em | answer_f1 | retrieval_ms | total_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_only` | 200 | 0 | - | - | 0.055 | 0.075 | - | 278.4 |
| `bm25` | 200 | 0 | 0.740 | 0.520 | 0.210 | 0.267 | 11.9 | 241.4 |
| `dense` | 200 | 0 | 0.762 | 0.535 | 0.170 | 0.235 | 9.6 | 235.6 |
| `hybrid_rrf` | 200 | 0 | 0.792 | 0.595 | 0.190 | 0.249 | 19.2 | 246.9 |
| `hybrid_weighted` | 200 | 0 | 0.795 | 0.605 | 0.210 | 0.281 | 18.7 | 245.8 |
| `hybrid_rerank` | 200 | 0 | **0.853** | **0.715** | **0.225** | **0.300** | 92.5 | 321.2 |

### 2. NLI Groundedness Check (100 questions, cited answers + `nli-deberta-v3-small` on CPU)

| mode | questions | errors | recall@5 | full_support@5 | grounded | avg_ms |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 100 | 0 | 0.760 | 0.550 | 0.207 | 6739.5 |
| `dense` | 100 | 0 | 0.795 | 0.590 | **0.263** | 6142.8 |
| `hybrid_rrf` | 100 | 0 | 0.820 | 0.640 | 0.245 | 7056.7 |
| `hybrid_weighted` | 100 | 0 | 0.815 | 0.640 | 0.248 | 6827.4 |
| `hybrid_rerank` | 100 | 0 | **0.870** | **0.750** | **0.263** | 6457.7 |

### 3. Bi-Encoder Fine-Tuning (`all-MiniLM-L6-v2` on 240 train / 60 test HotpotQA triplets)

**Held-out triplet split (60 test queries, 450 chunks):**

| metric | zero-shot | fine-tuned | delta |
|---|---:|---:|---:|
| `recall@1` | 0.483 | 0.450 | -0.033 |
| `recall@5` | 0.933 | 0.933 | +0.000 |
| `mrr@10` | 0.672 | 0.670 | -0.002 |
| `triplet_accuracy` | 0.750 | 0.750 | +0.000 |

**Downstream 200-question HotpotQA pooled retrieval (zero-shot vs. fine-tuned bi-encoder):**

| mode | zero-shot recall@5 | fine-tuned recall@5 | zero-shot full_support@5 | fine-tuned full_support@5 |
|---|---:|---:|---:|---:|
| `dense` | 0.762 | **0.788** (+0.025) | 0.535 | **0.595** (+0.060) |
| `hybrid_rrf` | 0.792 | **0.808** (+0.015) | 0.595 | **0.615** (+0.020) |
| `hybrid_weighted` | 0.795 | **0.815** (+0.020) | 0.605 | **0.635** (+0.030) |
| `hybrid_rerank` | 0.853 | 0.853 (+0.000) | 0.715 | 0.715 (+0.000) |

### Key Takeaways
- **Hybrid + reranking wins end-to-end:** `hybrid_rerank` lifts multi-hop `full_support@5` from `0.520` (`bm25`) and `0.535` (`dense`) to `0.715` (+18–19.5 pp) and quadruples `answer_em` (`0.055 → 0.225`) and `answer_f1` (`0.075 → 0.300`) over `llm_only`.
- **Quality vs. latency trade-off:** Cross-encoder reranking adds ~73 ms over `hybrid_rrf` retrieval (`19.2 ms → 92.5 ms`) for a +12.0 pp jump in `full_support@5` and +5.1 pp in `answer_f1`.
- **Fine-tuning helps no-rerank modes most:** Although the 60-query triplet holdout is noisy, the fine-tuned bi-encoder improves downstream 200-question `full_support@5` by **+6.0 pp on `dense`** (`0.535 → 0.595`) and **+3.0 pp on `hybrid_weighted`** (`0.605 → 0.635`), while `hybrid_rerank` already captures that headroom via cross-encoder rescoring.
- **Groundedness caveat:** Single-chunk NLI entailment stays around `0.21–0.26` on HotpotQA because multi-hop answers synthesize facts across two separate chunks (and abstentions/explanatory sentences are scored as `Neutral`).

## Hybrid RAG Architecture

![Hybrid RAG Architecture](assets/architecture.png)

## System Architecture

The project maintains a strict, modular separation of concerns designed for future extensibility:

```text
Hybrid-RAG-main/
├── assets/
│   └── architecture.png
├── rag_hybrid/
│   ├── app.py          # Gradio Web UI and main application entry point
│   ├── pipeline.py     # run_pipeline(): the query path and its ablation modes
│   ├── ingestion.py    # Document parsing (PyMuPDF, bs4) and chunking logic
│   ├── indexing.py     # Index building for BM25 and FAISS FlatIP (cosine similarity)
│   ├── retrieval.py    # Independent lexical and semantic search executors
│   ├── fusion.py       # RRF and Weighted fusion combination equations
│   ├── rerank.py       # ms-marco cross-encoder deep contextual rescoring
│   ├── generation.py   # Gemini and local Transformer answer generation
│   ├── verifier.py     # NLI groundedness check
│   ├── finetune.py     # Bi-encoder fine-tuning and comparison
│   ├── hotpot.py       # HotpotQA loading and scoring
│   ├── eval.py         # Evaluation of the pipeline modes on HotpotQA
│   ├── make_triplets.py # Training triplets from HotpotQA
│   ├── storage.py      # In-memory document storage and chunk retrieval
│   ├── config.py       # Centralized hyperparameters (Chunk dimensions, top_k values)
│   └── utils.py        # Centralized logging and helper functions
└── tests/              # Automated unit test suite
```

## Setup & Installation

**Prerequisites:** Python 3.10+ 

1. **Clone the Repository** and open a terminal in the project root.
2. **Install Dependencies** (or install as an editable package):
   ```bash
   pip install -e .
   # Or: pip install -r requirements.txt
   ```
3. **Get a Gemini API Key** (optional if using the Local backend):
   Visit [Google AI Studio](https://aistudio.google.com/app/apikey) to generate an API key, and either set `GOOGLE_API_KEY` or enter it in the UI.

## Usage

Start the system with the installed CLI entry point or as a module:

```bash
hybrid-rag
# Or: python -m rag_hybrid.app
```

The Gradio web interface will boot up locally (usually on `http://127.0.0.1:7860`).

### Run with Docker

```bash
docker build -t hybrid-rag-lab .
docker run --rm -p 7860:7860 -e GOOGLE_API_KEY="$GOOGLE_API_KEY" -v hybrid_rag_data:/app/data hybrid-rag-lab
```

### 1. Indexing Documents
Navigate to the **Indexing** tab. You can add as many PDFs, text snippets, and URLs as you like. Hitting "Index" will execute extraction, chunking, and dual-index (BM25 + FAISS) construction. The status box lists files or pages that could not be read. Text that is already indexed is not added twice. Indexed chunks and cached embeddings are saved to `data/` (configurable via `RAG_DATA_DIR`, or set `RAG_DATA_DIR=""` to disable) and automatically reloaded on startup. You can inspect indexed documents in the **Indexed Documents** table, remove an individual document with **Remove Document**, or wipe everything with **Clear Knowledge Base**.

### 2. Querying and Visualizing
Navigate to the **Query** tab. 
1. **Input API Key**: Enter your Gemini API Key securely.
2. **Select Pipeline Mode**: Choose one of the modes above.
3. **Tune Fusion** (optional): The Fusion Mode setting applies to `hybrid_rerank`. The alpha slider applies to `hybrid_weighted`, and to `hybrid_rerank` with Weighted Fusion Mode.
4. **Ask**: Submit your question.
5. **Insights**: The system displays the generated answer, the chunks sent to Gemini, and a **Retrieval Visualizer** table of the scores. A score cell is blank if that step did not run or the chunk was not reranked.

## Evaluation Scripts

Run scripts from the folder that contains `rag_hybrid/`. Set `GOOGLE_API_KEY`, or pass `api_key=` to `run_pipeline`.

```python
from rag_hybrid.ingestion import ingest_pdf
from rag_hybrid.indexing import indexer
from rag_hybrid.pipeline import run_pipeline, MODES

ingest_pdf("paper.pdf", "paper")
indexer.build_index()

for mode in MODES:
    result = run_pipeline("What is RRF?", mode=mode)
    print(mode, result.chunk_ids, result.answer)
```

- `alpha=` sets the lexical weight, and `fusion="rrf"` or `"weighted"` sets what `hybrid_rerank` reranks.
- `generate=False` runs retrieval only, without generating an answer.
- `backend="local"` uses the local model.
- `verify=True` fills `result.groundedness` with one verdict per sentence.
- If generation fails, `result.error` is `True` and `result.answer` holds the message, so skip those when scoring.

## Testing

Run the automated unit test suite from the repository root:

```bash
pytest -q
```

## Configuration Tuning
All system hyperparameters can be adjusted within `rag_hybrid/config.py`.

- `CHUNK_SIZE` and `CHUNK_OVERLAP` in embedding-model tokens (Default: 200, 40). Keep `CHUNK_SIZE` at 254 or below for `all-MiniLM-L6-v2`.
- `TOP_K_LEXICAL` and `TOP_K_SEMANTIC` (Default: 20, 20)
- `TOP_K_FUSED` to send to reranker (Default: 20)
- `TOP_K_RERANK` to send to Gemini (Default: 5)
- `RRF_K` constant (Default: 60)
- `GEMINI_MODEL_NAME` (Default: `gemini-3.8-flash`, which ignores the temperature setting)
- `MAX_OUTPUT_TOKENS` (Default: 4096, including the model's thinking tokens)
