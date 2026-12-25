from unittest.mock import patch
import pytest

from rag_hybrid.ingestion import ingest_text
from rag_hybrid.indexing import indexer
from rag_hybrid.pipeline import run_pipeline, IndexNotBuiltError, MODES
from rag_hybrid.generation import build_prompt, generate_answer, GenerationError
from rag_hybrid.config import TOP_K_RERANK


def test_pipeline_requires_built_index_for_retrieval_modes():
    with pytest.raises(IndexNotBuiltError):
        run_pipeline("What is RRF?", mode="hybrid_rerank", generate=False)


def test_pipeline_validates_arguments():
    with pytest.raises(ValueError, match="Unknown mode"):
        run_pipeline("q", mode="invalid_mode", generate=False)
    with pytest.raises(ValueError, match="Unknown fusion"):
        run_pipeline("q", mode="hybrid_rerank", fusion="bad", generate=False)
    with pytest.raises(ValueError, match="Unknown backend"):
        run_pipeline("q", mode="llm_only", backend="bad", generate=False)
    with pytest.raises(ValueError, match="Unknown answer_style"):
        run_pipeline("q", mode="llm_only", answer_style="bad", generate=False)


def test_all_retrieval_modes_run_and_bound_top_k():
    for i in range(8):
        ingest_text(
            f"Document {i} explains reciprocal rank fusion and cross encoder reranking in detail.",
            doc_name=f"doc_{i}",
        )
    indexer.build_index()

    for mode in MODES:
        if mode == "llm_only":
            continue
        res = run_pipeline("reciprocal rank fusion", mode=mode, generate=False)
        assert 1 <= len(res.chunk_ids) <= TOP_K_RERANK
        if mode == "bm25":
            assert res.bm25_scores is not None
            assert res.dense_scores is None
        elif mode == "dense":
            assert res.dense_scores is not None
            assert res.bm25_scores is None
        elif mode == "hybrid_rerank":
            assert res.rerank_scores is not None


def test_build_prompt_and_missing_api_key():
    ingest_text("FAISS IndexFlatIP computes cosine similarity on normalized vectors.", doc_name="faiss_note")
    system, user = build_prompt("How does FAISS compute cosine similarity?", [0], answer_style="cited")
    assert "Use only the provided context" in system
    assert "[Chunk ID 0]" in user
    assert "Cite chunk IDs" in user

    _, short_user = build_prompt("Question?", None, answer_style="short")
    assert "Reply with only the answer" in short_user

    with pytest.raises(GenerationError, match="No context retrieved"):
        build_prompt("Question?", [], answer_style="cited")

    with pytest.raises(GenerationError, match="API Key is missing"):
        generate_answer("", "Question?", None, backend="gemini")


def test_pipeline_generation_and_verification_integration():
    ingest_text("FAISS uses normalized vectors for cosine similarity.", doc_name="doc")
    indexer.build_index()

    fake_verdicts = [{"sentence": "FAISS uses normalized vectors.", "verdict": "Entailed", "score": 0.96, "chunk_id": 0}]
    with patch("rag_hybrid.pipeline.generate_answer", return_value="FAISS uses normalized vectors. [Chunk ID 0]"), \
         patch("rag_hybrid.pipeline.verifier.verify", return_value=fake_verdicts):
        res = run_pipeline("How does FAISS work?", mode="hybrid_rerank", api_key="test-key", verify=True)

    assert not res.error
    assert "FAISS uses normalized vectors." in res.answer
    assert res.groundedness == fake_verdicts
