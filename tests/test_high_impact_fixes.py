"""Tests for OCR fallback, TXT/MD uploads, URL size cap, Gemini retries, and NLI improvements."""
import sys
from unittest.mock import MagicMock, patch

import pytest
from google import genai

from rag_hybrid import generation, ingestion
from rag_hybrid.storage import storage
from rag_hybrid.verifier import GroundednessVerifier, split_sentences

if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from rag_hybrid import app  # noqa: E402


class _ImageOnlyPage:
    def get_text(self, mode="text"):
        return [] if mode == "blocks" else ""

    def get_pixmap(self, dpi=200):
        pix = MagicMock()
        pix.tobytes.return_value = b"\x89PNGfake"
        return pix


class _SinglePageDoc:
    def __init__(self, page):
        self._page = page
        self.needs_pass = False

    def __len__(self):
        return 1

    def load_page(self, idx):
        return self._page

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_ingest_pdf_falls_back_to_ocr_for_image_only_pages():
    fake_ocr = MagicMock(return_value=([[[], "Hybrid RAG Architecture Diagram", 0.99]], None))
    doc = _SinglePageDoc(_ImageOnlyPage())
    with patch.object(ingestion.pymupdf, "open", return_value=doc), \
         patch.object(ingestion, "_get_ocr_engine", return_value=fake_ocr):
        ids = ingestion.ingest_pdf("diagram.pdf", "diagram.pdf")

    assert len(ids) == 1
    assert "Hybrid RAG Architecture Diagram" in storage.get_chunk(ids[0])["text"]
    fake_ocr.assert_called_once()


def test_ingest_txt_and_md_files_via_app_handler(tmp_path):
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Hybrid RAG\n\nBM25 and FAISS work together.", encoding="utf-8")

    status, docs_df, _ = app.handle_index_pdf([str(md_file)])
    assert "1 chunks" in status
    assert list(docs_df["Document"]) == ["notes.md"]
    assert list(docs_df["Source"]) == ["FILE"]


def test_ingest_url_enforces_size_limit():
    big_header_resp = MagicMock()
    big_header_resp.headers = {"Content-Type": "text/html", "Content-Length": str(ingestion.MAX_URL_BYTES + 1)}
    big_header_resp.raise_for_status.return_value = None

    with patch.object(ingestion.requests, "get", return_value=big_header_resp):
        with pytest.raises(ingestion.IngestionError, match="exceeds 5 MB"):
            ingestion.ingest_url("https://example.com/huge.html")
    big_header_resp.close.assert_called_once()

    stream_resp = MagicMock()
    stream_resp.headers = {"Content-Type": "text/html"}
    stream_resp.raise_for_status.return_value = None
    stream_resp.iter_content.return_value = [b"a" * (3 * 1024 * 1024), b"b" * (3 * 1024 * 1024)]

    with patch.object(ingestion.requests, "get", return_value=stream_resp):
        with pytest.raises(ingestion.IngestionError, match="exceeds 5 MB"):
            ingestion.ingest_url("https://example.com/stream.html")
    stream_resp.close.assert_called_once()


def test_gemini_retries_transient_429_and_fails_fast_on_401():
    ok_resp = MagicMock(text="Recovered answer", candidates=[])
    retry_client = MagicMock()
    retry_client.models.generate_content.side_effect = [RuntimeError("429 RESOURCE_EXHAUSTED"), ok_resp]

    with patch.object(genai, "Client", return_value=retry_client), \
         patch.object(generation.time, "sleep") as mock_sleep:
        answer = generation.generate_answer("key", "q", None, backend="gemini")

    assert answer == "Recovered answer"
    assert retry_client.models.generate_content.call_count == 2
    mock_sleep.assert_called_once()
    retry_client.close.assert_called_once()

    auth_client = MagicMock()
    auth_client.models.generate_content.side_effect = RuntimeError("401 API key invalid")
    with patch.object(genai, "Client", return_value=auth_client), \
         patch.object(generation.time, "sleep") as mock_sleep2:
        with pytest.raises(generation.GenerationError, match="401"):
            generation.generate_answer("bad-key", "q", None, backend="gemini")
    assert auth_client.models.generate_content.call_count == 1
    mock_sleep2.assert_not_called()


def test_verifier_preserves_abbreviations_and_skips_abstentions():
    text = "Dr. Smith compared e.g. BM25 vs. FAISS in Fig. 2. The U.S. team confirmed the results."
    assert split_sentences(text) == [
        "Dr. Smith compared e.g. BM25 vs. FAISS in Fig. 2.",
        "The U.S. team confirmed the results.",
    ]

    cid = storage.add_chunk("Paris is the capital of France.", {"source": "TEXT"})
    v = GroundednessVerifier()
    with patch.object(v, "_predict", return_value=[{"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02}]) as spy:
        verdicts = v.verify(
            "Paris is the capital of France. The provided context does not contain enough information about Germany.",
            [cid],
        )

    assert len(verdicts) == 1
    assert verdicts[0]["sentence"] == "Paris is the capital of France."
    assert spy.call_count == 1
