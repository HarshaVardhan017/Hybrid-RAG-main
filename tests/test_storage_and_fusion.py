import pytest

from rag_hybrid.storage import DocumentStorage
from rag_hybrid.fusion import (
    reciprocal_rank_fusion,
    min_max_normalize,
    weighted_fusion,
    sort_fused_results,
)
from rag_hybrid.indexing import PositiveIDFBM25


def test_storage_add_deduplicate_and_clear():
    store = DocumentStorage()
    id1 = store.add_chunk("Hybrid RAG combines BM25 and FAISS.", {"source": "TEXT", "document_name": "a"})
    id2 = store.add_chunk("Cross-encoders score query-chunk pairs jointly.", {"source": "TEXT", "document_name": "a"})
    id_dup = store.add_chunk("Hybrid RAG combines BM25 and FAISS.", {"source": "TEXT", "document_name": "b"})

    assert id1 == 0
    assert id2 == 1
    assert id_dup == id1
    assert len(store.get_all_chunks()) == 2
    assert store.get_chunk(id1)["metadata"]["document_name"] == "a"

    store.clear()
    assert store.get_all_chunks() == []
    assert store.add_chunk("Fresh chunk", {"source": "TEXT"}) == 0


def test_reciprocal_rank_fusion_math():
    lex = {10: 8.5, 20: 3.1}
    sem = {20: 0.92, 30: 0.77}
    fused = reciprocal_rank_fusion(lex, sem, k=60)

    # Chunk 20 is rank 2 in lex and rank 1 in sem
    assert fused[20] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[10] == pytest.approx(1.0 / 61)
    assert fused[30] == pytest.approx(1.0 / 62)
    ranked = sort_fused_results(fused, top_k=2)
    assert [cid for cid, _ in ranked] == [20, 10]


def test_min_max_and_weighted_fusion():
    assert min_max_normalize({}) == {}
    assert min_max_normalize({1: 5.0, 2: 5.0}) == {1: 1.0, 2: 1.0}

    lex = {1: 10.0, 2: 0.0}
    sem = {2: 0.8, 3: 0.4}
    assert weighted_fusion(lex, sem, alpha=1.0)[1] == pytest.approx(1.0)
    assert weighted_fusion(lex, sem, alpha=0.0)[2] == pytest.approx(1.0)

    half = weighted_fusion(lex, sem, alpha=0.5)
    assert half[1] == pytest.approx(0.5)
    assert half[2] == pytest.approx(0.5)
    assert half[3] == pytest.approx(0.0)


def test_positive_idf_bm25_matches_single_chunk_corpus():
    bm25 = PositiveIDFBM25([["hybrid", "retrieval", "bm25"]])
    scores = bm25.get_scores(["bm25"])
    assert scores[0] > 0.0
