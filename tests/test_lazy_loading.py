"""Tests verifying that heavy models are loaded lazily on first use, not at import time."""
from unittest.mock import patch

import sentence_transformers
import transformers

from rag_hybrid import ingestion
from rag_hybrid.indexing import Indexer
from rag_hybrid.rerank import Reranker
from rag_hybrid.pipeline import run_pipeline
from rag_hybrid.storage import storage


def test_tokenizer_loads_lazily_and_is_cached():
    with patch.object(ingestion, "_tokenizer", None), \
         patch.object(transformers.AutoTokenizer, "from_pretrained", wraps=transformers.AutoTokenizer.from_pretrained) as spy:
        # Reloading or checking state before use does not load the tokenizer
        assert ingestion._tokenizer is None
        assert spy.call_count == 0

        ingestion.chunk_text("First call triggers tokenizer load.")
        ingestion.chunk_text("Second call reuses cached tokenizer.")
        assert spy.call_count == 1


def test_indexer_loads_encoder_lazily_and_caches_it():
    with patch.object(sentence_transformers, "SentenceTransformer", wraps=sentence_transformers.SentenceTransformer) as spy:
        idx = Indexer()
        assert idx._encoder is None
        assert spy.call_count == 0

        _ = idx.encoder
        _ = idx.embedding_dim
        assert spy.call_count == 1


def test_reranker_loads_cross_encoder_lazily():
    with patch.object(sentence_transformers, "CrossEncoder", wraps=sentence_transformers.CrossEncoder) as spy:
        rr = Reranker()
        assert rr._model is None
        assert spy.call_count == 0

        # Empty candidate list should not trigger model loading
        assert rr.rerank("query", []) == []
        assert spy.call_count == 0

        cid = storage.add_chunk("Hybrid RAG uses BM25 and FAISS.", {"source": "TEXT"})
        scored = rr.rerank("BM25", [(cid, 0.5)])
        assert len(scored) == 1
        assert spy.call_count == 1

        # Second call reuses the loaded model
        rr.rerank("FAISS", [(cid, 0.5)])
        assert spy.call_count == 1


def test_non_rerank_modes_do_not_load_cross_encoder():
    from rag_hybrid.indexing import indexer
    from rag_hybrid.rerank import reranker

    ingestion.ingest_text("BM25 lexical search finds exact keywords.", doc_name="doc")
    indexer.build_index()

    with patch.object(reranker, "_model", None), \
         patch.object(sentence_transformers, "CrossEncoder") as spy:
        for mode in ("bm25", "dense", "hybrid_rrf", "hybrid_weighted"):
            res = run_pipeline("BM25 lexical", mode=mode, generate=False)
            assert res.chunk_ids
        assert spy.call_count == 0
        assert reranker._model is None
