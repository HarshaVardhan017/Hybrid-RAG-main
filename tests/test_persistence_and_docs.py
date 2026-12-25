"""Tests for disk persistence and per-document listing/removal."""
import sys
from unittest.mock import MagicMock, patch

from rag_hybrid import indexing
from rag_hybrid.indexing import indexer
from rag_hybrid.ingestion import ingest_text
from rag_hybrid.pipeline import run_pipeline
from rag_hybrid.storage import storage

if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from rag_hybrid import app  # noqa: E402


def test_storage_and_indexer_roundtrip_persistence(tmp_path):
    ingest_text("BM25 handles exact keyword search.", doc_name="bm25.pdf")
    ingest_text("FAISS handles dense vector search.", doc_name="faiss.pdf")
    indexer.build_index()

    persist_dir = str(tmp_path / "kb")
    storage.save(persist_dir)
    indexer.save(persist_dir)

    # Simulate fresh process restart
    storage.clear()
    indexer.reset()
    assert not indexer.has_index()

    assert storage.load(persist_dir) is True
    with patch.object(indexer, "_load_encoder") as mock_load_encoder:
        assert indexer.load(persist_dir) is True
        # Cached embeddings are loaded from disk without needing to load the bi-encoder
        mock_load_encoder.assert_not_called()

    assert indexer.has_index()
    assert len(storage.get_all_chunks()) == 2
    res = run_pipeline("keyword search", mode="bm25", generate=False)
    assert res.chunk_ids[0] == 0


def test_model_mismatch_recomputes_embeddings_on_load(tmp_path):
    ingest_text("Cross encoders rescore top candidates.", doc_name="rerank.pdf")
    indexer.build_index()

    persist_dir = str(tmp_path / "kb_mismatch")
    storage.save(persist_dir)
    indexer.save(persist_dir)

    storage.clear()
    indexer.reset()
    storage.load(persist_dir)

    with patch.object(indexing, "EMBEDDING_MODEL_NAME", "custom/finetuned-minilm"):
        assert indexer.load(persist_dir) is True
    assert indexer.has_index()
    assert 0 in indexer.embedding_cache


def test_list_and_remove_single_document_in_app(tmp_path):
    persist_dir = str(tmp_path / "app_kb")
    with patch.object(app, "PERSIST_DIR", persist_dir):
        ingest_text("Alpha document about BM25.", doc_name="alpha.pdf")
        ingest_text("Beta document about FAISS.", doc_name="beta.pdf")
        indexer.build_index()
        app._persist()

        docs = storage.list_documents()
        assert [d["document_name"] for d in docs] == ["alpha.pdf", "beta.pdf"]

        status, docs_df, _ = app.handle_delete_document("alpha.pdf")
        assert "Removed 'alpha.pdf'" in status
        assert list(docs_df["Document"]) == ["beta.pdf"]
        assert indexer.has_index()
        # Only beta remains in storage and embedding cache
        assert len(storage.get_all_chunks()) == 1
        assert len(indexer.embedding_cache) == 1

        # Removing the last document resets the index cleanly
        status2, docs_df2, _ = app.handle_delete_document("beta.pdf")
        assert "Removed 'beta.pdf'" in status2
        assert len(docs_df2) == 0
        assert not indexer.has_index()
