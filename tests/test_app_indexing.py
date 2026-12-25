"""Tests for indexing callbacks in app.py, including skipping redundant rebuilds."""
import sys
from unittest.mock import MagicMock, patch

if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from rag_hybrid import app  # noqa: E402
from rag_hybrid.indexing import indexer  # noqa: E402


def test_reindexing_duplicate_text_skips_index_rebuild():
    with patch.object(indexer, "build_index", wraps=indexer.build_index) as spy:
        first, docs_df, _ = app.handle_index_text("Hybrid RAG combines BM25 and FAISS.")
        assert "1 chunks" in first
        assert len(docs_df) == 1
        assert spy.call_count == 1

        second, docs_df2, _ = app.handle_index_text("Hybrid RAG combines BM25 and FAISS.")
        assert "Already indexed" in second
        assert len(docs_df2) == 1
        # No new chunks added and index is already built -> no redundant rebuild
        assert spy.call_count == 1
