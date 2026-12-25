"""Tests verifying that cross-encoder scores are preserved for all candidates, including dropped ones."""
import sys
from unittest.mock import MagicMock, patch

from rag_hybrid.config import TOP_K_RERANK
from rag_hybrid.indexing import indexer
from rag_hybrid.ingestion import ingest_text
from rag_hybrid.pipeline import run_pipeline
from rag_hybrid.rerank import reranker

if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from rag_hybrid import app  # noqa: E402


def test_rerank_scores_include_dropped_candidates():
    for i in range(8):
        ingest_text(
            f"Candidate {i} discusses hybrid retrieval with bm25 and faiss vectors.",
            doc_name=f"doc_{i}",
        )
    indexer.build_index()

    res = run_pipeline("hybrid retrieval bm25 faiss", mode="hybrid_rerank", generate=False)

    assert len(res.candidates) == 8
    assert len(res.chunk_ids) == TOP_K_RERANK
    assert res.rerank_scores is not None
    # Every candidate has a cross-encoder score, including the 3 dropped ones
    assert set(res.rerank_scores.keys()) == {cid for cid, _ in res.candidates}
    assert all(isinstance(score, float) for score in res.rerank_scores.values())
    # Default reranker.rerank() still respects TOP_K_RERANK
    assert len(reranker.rerank("hybrid retrieval", res.candidates)) == TOP_K_RERANK


def test_visualizer_table_shows_cross_encoder_scores_for_dropped_rows():
    for i in range(7):
        ingest_text(
            f"Passage {i} about reciprocal rank fusion and cross encoder scoring.",
            doc_name=f"doc_{i}",
        )
    indexer.build_index()

    with patch("rag_hybrid.pipeline.generate_answer", return_value="Answer [Chunk ID 0]"):
        answer, df, *_ = app.handle_query(
            "test-key",
            "reciprocal rank fusion",
            "hybrid_rerank",
            "RRF Mode",
            0.5,
            backend="gemini",
            verify=False,
        )

    assert answer == "Answer [Chunk ID 0]"
    assert len(df) == 7
    dropped_rows = df[df["Final Rank"] == "Dropped"]
    assert len(dropped_rows) == 7 - TOP_K_RERANK
    assert dropped_rows["Cross-Encoder Score"].notna().all()
    # Kept rows appear first (ranks 1..5), followed by Dropped rows
    assert list(df["Final Rank"][:TOP_K_RERANK]) == list(range(1, TOP_K_RERANK + 1))
