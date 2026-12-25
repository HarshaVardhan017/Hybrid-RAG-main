"""Tests for per-stage latency telemetry, eval avg_ms, and packaging metadata."""
import pathlib
import sys
import tomllib
from unittest.mock import MagicMock, patch

from rag_hybrid.eval import summarize
from rag_hybrid.indexing import indexer
from rag_hybrid.ingestion import ingest_text
from rag_hybrid.pipeline import run_pipeline

if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from rag_hybrid import app  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_pipeline_records_stage_timings_per_mode():
    ingest_text("BM25 and FAISS power hybrid retrieval with cross-encoder reranking.", doc_name="doc")
    indexer.build_index()

    bm25_res = run_pipeline("hybrid retrieval", mode="bm25", generate=False)
    assert "bm25" in bm25_res.timings_ms
    assert "total" in bm25_res.timings_ms
    assert "dense" not in bm25_res.timings_ms
    assert "rerank" not in bm25_res.timings_ms
    assert all(v >= 0.0 for v in bm25_res.timings_ms.values())

    fake_verdicts = [{"sentence": "Hybrid retrieval works.", "verdict": "Entailed", "score": 0.9, "chunk_id": 0}]
    with patch("rag_hybrid.pipeline.generate_answer", return_value="Hybrid retrieval works. [Chunk ID 0]"), \
         patch("rag_hybrid.pipeline.verifier.verify", return_value=fake_verdicts):
        full_res = run_pipeline("hybrid retrieval", mode="hybrid_rerank", api_key="k", verify=True)

    for stage in ("bm25", "dense", "fusion", "rerank", "generation", "verification", "total"):
        assert stage in full_res.timings_ms
        assert full_res.timings_ms[stage] >= 0.0


def test_app_formats_latency_and_eval_summarizes_avg_ms():
    ingest_text("Reciprocal rank fusion combines rankings.", doc_name="doc")
    indexer.build_index()

    with patch("rag_hybrid.pipeline.generate_answer", return_value="RRF combines rankings. [Chunk ID 0]"):
        _, _, _, _, _, latency_text = app.handle_query(
            "test-key", "What is RRF?", "hybrid_rerank", "RRF Mode", 0.5, backend="gemini", verify=False
        )
    assert latency_text.startswith("Total:")
    assert "BM25:" in latency_text
    assert "Rerank:" in latency_text
    assert "Generation:" in latency_text

    records = [
        {"mode": "bm25", "error": False, "recall": 1.0, "full_support": 1.0, "latency_ms": 10.0},
        {"mode": "bm25", "error": False, "recall": 0.5, "full_support": 0.0, "latency_ms": 20.0},
    ]
    summary = summarize(records, ["bm25"])
    assert summary["bm25"]["avg_ms"] == 15.0


def test_pyproject_and_dockerfile_are_valid():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "hybrid-rag-lab"
    scripts = pyproject["project"]["scripts"]
    assert scripts["hybrid-rag"] == "rag_hybrid.app:main"
    assert callable(app.main)

    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 7860" in dockerfile
    assert "rag_hybrid.app" in dockerfile
