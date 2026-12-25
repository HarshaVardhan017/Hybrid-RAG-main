from unittest.mock import MagicMock, patch
import pymupdf
import pytest

from rag_hybrid import ingestion
from rag_hybrid.config import CHUNK_SIZE
from rag_hybrid.storage import storage

HAS_REAL_PYMUPDF = not getattr(pymupdf, "__stub__", False)


class _FakePage:
    def __init__(self, blocks=None, error=None):
        self._blocks = blocks or []
        self._error = error

    def get_text(self, mode="text"):
        assert mode == "blocks"
        if self._error:
            raise self._error
        return self._blocks


class _FakeDoc:
    def __init__(self, pages, needs_pass=False):
        self._pages = pages
        self.needs_pass = needs_pass
        self.closed = False

    def __len__(self):
        return len(self._pages)

    def load_page(self, idx):
        page = self._pages[idx]
        if isinstance(page, Exception):
            raise page
        return page

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def test_chunk_text_respects_token_limit_and_handles_oversized_words():
    long_para = " ".join(f"word{i}" for i in range(450))
    chunks = ingestion.chunk_text(long_para)
    assert len(chunks) >= 3
    for ch in chunks:
        total_tokens = sum(cnt for _, cnt in ingestion._count_word_tokens(ch))
        assert total_tokens <= CHUNK_SIZE

    giant_unspaced = "x" * (CHUNK_SIZE * 8)
    giant_chunks = ingestion.chunk_text(giant_unspaced)
    assert len(giant_chunks) >= 2


def test_split_into_chunks_skips_punctuation_only_text():
    assert ingestion.split_into_chunks("... --- !!!", source="TEXT", doc_name="punct") == []
    assert storage.get_all_chunks() == []


def test_ingest_pdf_extracts_blocks_skips_images_and_tracks_failures():
    doc = _FakeDoc([
        _FakePage([
            (0, 0, 10, 10, "First paragraph on page 1.", 0, 0),
            (0, 10, 10, 20, "<raw image bytes>", 1, 1),
            (0, 20, 10, 30, "Second paragraph on page 1.", 2, 0),
        ]),
        RuntimeError("corrupt page tree"),
        _FakePage([(0, 0, 10, 10, "Final page content.", 0, 0)]),
    ])
    failed = []
    with patch.object(ingestion.pymupdf, "open", return_value=doc) as mock_open:
        ids = ingestion.ingest_pdf("report.pdf", "report.pdf", failed)

    mock_open.assert_called_once_with("report.pdf", filetype="pdf")
    assert doc.closed
    assert failed == [2]
    assert len(ids) == 2
    assert storage.get_chunk(ids[0])["metadata"]["page_number"] == 1
    assert "<raw image bytes>" not in storage.get_chunk(ids[0])["text"]
    assert storage.get_chunk(ids[1])["metadata"]["page_number"] == 3


def test_ingest_pdf_rejects_password_protected_files():
    doc = _FakeDoc([], needs_pass=True)
    with patch.object(ingestion.pymupdf, "open", return_value=doc):
        with pytest.raises(ingestion.IngestionError, match="password-protected"):
            ingestion.ingest_pdf("secret.pdf", "secret.pdf")
    assert doc.closed


@pytest.mark.skipif(not HAS_REAL_PYMUPDF, reason="Requires real PyMuPDF binary")
def test_ingest_pdf_end_to_end_with_real_pymupdf(tmp_path):
    pdf_path = tmp_path / "real_sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Reciprocal Rank Fusion merges lexical and dense rankings.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "DeBERTa NLI verifies sentence-level groundedness.")
    doc.save(str(pdf_path))
    doc.close()

    failed = []
    ids = ingestion.ingest_pdf(str(pdf_path), "real_sample.pdf", failed)
    assert failed == []
    assert len(ids) == 2
    assert "Reciprocal Rank Fusion" in storage.get_chunk(ids[0])["text"]
    assert storage.get_chunk(ids[0])["metadata"]["page_number"] == 1
    assert storage.get_chunk(ids[1])["metadata"]["page_number"] == 2


def test_ingest_url_strips_boilerplate_and_sends_user_agent():
    html = b"""
    <html>
      <head><style>.x{}</style><script>alert(1)</script></head>
      <body>
        <nav>Menu link</nav>
        <main><p>BM25 handles exact keyword queries cleanly.</p></main>
        <footer>Copyright notice</footer>
      </body>
    </html>
    """
    resp = MagicMock()
    resp.content = html
    resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    resp.raise_for_status.return_value = None

    with patch.object(ingestion.requests, "get", return_value=resp) as mock_get:
        ids = ingestion.ingest_url("https://example.com/rag")

    assert mock_get.call_args.kwargs["headers"]["User-Agent"] == ingestion.URL_USER_AGENT
    assert len(ids) == 1
    chunk_text = storage.get_chunk(ids[0])["text"]
    assert "BM25 handles exact keyword queries cleanly." in chunk_text
    assert "Menu link" not in chunk_text
    assert "Copyright notice" not in chunk_text


def test_ingest_url_rejects_invalid_scheme_and_binary_content_type():
    with pytest.raises(ingestion.IngestionError, match="http:// and https://"):
        ingestion.ingest_url("file:///etc/passwd")

    with pytest.raises(ingestion.IngestionError, match="http:// and https://"):
        ingestion.ingest_url("not-a-url")

    pdf_resp = MagicMock()
    pdf_resp.headers = {"Content-Type": "application/pdf"}
    pdf_resp.raise_for_status.return_value = None
    with patch.object(ingestion.requests, "get", return_value=pdf_resp):
        with pytest.raises(ingestion.IngestionError, match="unsupported content type"):
            ingestion.ingest_url("https://example.com/paper.pdf")

    plain_resp = MagicMock()
    plain_resp.headers = {"Content-Type": "text/plain; charset=utf-8"}
    plain_resp.text = "Plain text document body."
    plain_resp.raise_for_status.return_value = None
    with patch.object(ingestion.requests, "get", return_value=plain_resp):
        ids = ingestion.ingest_url("https://example.com/notes.txt")
    assert len(ids) == 1
    assert storage.get_chunk(ids[0])["text"] == "Plain text document body."
