import re
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import pymupdf
from typing import List, Optional, Tuple

from rag_hybrid.config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL_NAME
from rag_hybrid.utils import get_logger, normalize_text
from rag_hybrid.storage import storage

logger = get_logger(__name__)

_tokenizer = None

def _get_tokenizer():
    """Loads the embedding model tokenizer on first use."""
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        logger.info(f"Loading tokenizer: {EMBEDDING_MODEL_NAME}")
        _tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
    return _tokenizer

class IngestionError(Exception):
    """Raised when a document cannot be read at all."""

def _count_word_tokens(text: str) -> List[Tuple[str, int]]:
    """
    Returns (word, token_count) pairs. A single "word" longer than CHUNK_SIZE
    tokens (e.g. text written without spaces) is halved until each piece fits.
    """
    words = text.split()
    if not words:
        return []

    token_ids = _get_tokenizer()(words, add_special_tokens=False, verbose=False)["input_ids"]
    units = []
    for word, ids in zip(words, token_ids):
        if len(ids) > CHUNK_SIZE and len(word) > 1:
            mid = len(word) // 2
            units += _count_word_tokens(word[:mid]) + _count_word_tokens(word[mid:])
        else:
            units.append((word, len(ids)))
    return units

def chunk_text(text: str) -> List[str]:
    """
    Splits text into chunks of at most CHUNK_SIZE tokens, with up to
    CHUNK_OVERLAP tokens repeated between neighbouring chunks.

    A paragraph is kept whole when it fits in one chunk and the current chunk is
    already at least half full. Otherwise it is split between words.
    """
    chunks: List[str] = []
    current: List[Tuple[str, int]] = []
    current_len = 0

    def flush(next_len: int):
        """Saves the current chunk and starts the next one with the overlap."""
        nonlocal current, current_len
        chunks.append(" ".join(word for word, _ in current))

        # The overlap must leave room for what comes next
        budget = min(CHUNK_OVERLAP, CHUNK_SIZE - next_len)
        overlap: List[Tuple[str, int]] = []
        overlap_len = 0
        for word, n_tokens in reversed(current):
            if overlap_len + n_tokens > budget:
                break
            overlap.append((word, n_tokens))
            overlap_len += n_tokens
        current, current_len = overlap[::-1], overlap_len

    # Paragraph-aware split
    for para in re.split(r'\n\s*\n', text):
        units = _count_word_tokens(normalize_text(para))
        para_len = sum(n_tokens for _, n_tokens in units)

        if (current_len >= CHUNK_SIZE // 2
                and para_len <= CHUNK_SIZE
                and current_len + para_len > CHUNK_SIZE):
            flush(para_len)

        for word, n_tokens in units:
            if current and current_len + n_tokens > CHUNK_SIZE:
                flush(n_tokens)
            current.append((word, n_tokens))
            current_len += n_tokens

    if current:
        chunks.append(" ".join(word for word, _ in current))

    return chunks

def split_into_chunks(text: str, source: str, doc_name: str, page_number: Optional[int] = None) -> List[int]:
    """
    Splits text into token-limited, paragraph-aware chunks and stores them.
    
    Args:
        text (str): Raw text to chunk.
        source (str): Source type (e.g., 'PDF', 'URL', 'TEXT').
        doc_name (str): Name or path of the document.
        page_number (int, optional): Page number reference if applicable.
        
    Returns:
        List[int]: The chunk_ids holding this text, including ones stored earlier.
    """
    # Drop chunks without a single word character: BM25 gets no tokens from them
    chunks = [chunk for chunk in chunk_text(text) if re.search(r"\w", chunk)]
        
    # Store chunks
    chunk_ids = []
    for chunk in chunks:
        metadata = {
            "source": source,
            "document_name": doc_name,
        }
        if page_number is not None:
            metadata["page_number"] = page_number
            
        chunk_id = storage.add_chunk(chunk, metadata)
        chunk_ids.append(chunk_id)
        
    logger.info(f"Chunked {doc_name} into {len(chunk_ids)} chunks.")
    return chunk_ids

def ingest_pdf(file_path: str, doc_name: str, failed_pages: Optional[List[int]] = None) -> List[int]:
    """
    Extracts text from a PDF, chunks it, and adds to storage.

    A page that cannot be read is skipped, and its number is appended to
    failed_pages if a list is given.

    Raises:
        IngestionError: If the file cannot be opened.
    """
    logger.info(f"Ingesting PDF: {doc_name}")
    chunk_ids = []
    try:
        pdf = pymupdf.open(file_path, filetype="pdf")
        if pdf.needs_pass:
            pdf.close()
            raise ValueError("PDF is password-protected")
    except Exception as e:
        logger.error(f"Error opening PDF {file_path}: {e}")
        raise IngestionError(f"could not open the PDF ({str(e) or type(e).__name__})") from e

    with pdf:
        for i in range(len(pdf)):
            try:
                page = pdf.load_page(i)
                blocks = [
                    block[4].strip()
                    for block in page.get_text("blocks")
                    if block[6] == 0 and block[4].strip()
                ]
                text = "\n\n".join(blocks)
                if not text:
                    fallback = page.get_text("text")
                    text = fallback.strip() if isinstance(fallback, str) else ""
                if not text:
                    text = _ocr_page(page)
                if text:
                    # Treat each page's text as a segment to chunk to maintain page metadata
                    page_chunk_ids = split_into_chunks(text, source="PDF", doc_name=doc_name, page_number=i+1)
                    chunk_ids.extend(page_chunk_ids)
            except Exception as e:
                logger.error(f"Error reading page {i+1} of PDF {file_path}: {e}")
                if failed_pages is not None:
                    failed_pages.append(i+1)
    return chunk_ids

def ingest_text_file(file_path: str, doc_name: str) -> List[int]:
    """
    Reads a UTF-8 .txt or .md file, chunks it, and adds it to storage.

    Raises:
        IngestionError: If the file cannot be read.
    """
    logger.info(f"Ingesting text file: {doc_name}")
    try:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {e}")
        raise IngestionError(f"could not read the file ({str(e) or type(e).__name__})") from e
    return split_into_chunks(text, source="FILE", doc_name=doc_name)

URL_USER_AGENT = "Hybrid-RAG-Lab/1.0 (+https://github.com/HarshaVardhan017/Hybrid-RAG-main)"
MAX_URL_BYTES = 5 * 1024 * 1024  # 5 MB safety cap for fetched web pages

_ocr_engine = None
_ocr_unavailable = False

def _get_ocr_engine():
    """Loads RapidOCR lazily on first scanned/image-only PDF page."""
    global _ocr_engine, _ocr_unavailable
    if _ocr_unavailable:
        return None
    if _ocr_engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            logger.info("Loading RapidOCR engine for image-only PDF page...")
            _ocr_engine = RapidOCR()
        except ImportError:
            _ocr_unavailable = True
            logger.warning("rapidocr-onnxruntime is not installed; skipping OCR for image-only PDF pages.")
            return None
    return _ocr_engine

def _ocr_page(page) -> str:
    """Renders a PDF page at 200 DPI and extracts text with RapidOCR if available."""
    engine = _get_ocr_engine()
    if engine is None:
        return ""
    pix = page.get_pixmap(dpi=200)
    result, _ = engine(pix.tobytes("png"))
    if not result:
        return ""
    return "\n".join(line[1].strip() for line in result if len(line) > 1 and line[1].strip())

def ingest_url(url: str) -> List[int]:
    """
    Extracts content from a web URL, cleans it, chunks it, and adds to storage.

    Raises:
        IngestionError: If the URL is invalid, cannot be fetched, or returns
            non-text content.
    """
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise IngestionError("could not load the URL (only http:// and https:// URLs are supported)")

    logger.info(f"Ingesting URL: {url}")
    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": URL_USER_AGENT}, stream=True)
        try:
            response.raise_for_status()

            content_type = (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type and not (content_type.startswith("text/") or content_type == "application/xhtml+xml"):
                raise IngestionError(f"could not load the URL (unsupported content type: {content_type})")

            content_length = response.headers.get("Content-Length")
            if isinstance(content_length, str) and content_length.isdigit() and int(content_length) > MAX_URL_BYTES:
                raise IngestionError(f"could not load the URL (response exceeds {MAX_URL_BYTES // (1024 * 1024)} MB limit)")

            chunks_buf = []
            total_bytes = 0
            iter_fn = getattr(response, "iter_content", None)
            if callable(iter_fn):
                for part in iter_fn(chunk_size=65536):
                    if not isinstance(part, (bytes, bytearray)):
                        break
                    total_bytes += len(part)
                    if total_bytes > MAX_URL_BYTES:
                        raise IngestionError(
                            f"could not load the URL (response exceeds {MAX_URL_BYTES // (1024 * 1024)} MB limit)"
                        )
                    chunks_buf.append(part)

            raw_bytes = b"".join(chunks_buf) if chunks_buf else getattr(response, "content", b"")
            if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) > MAX_URL_BYTES:
                raise IngestionError(f"could not load the URL (response exceeds {MAX_URL_BYTES // (1024 * 1024)} MB limit)")

            if content_type == "text/plain":
                text = raw_bytes.decode("utf-8", errors="replace") if chunks_buf else response.text
            else:
                soup = BeautifulSoup(raw_bytes, "html.parser")
                # Remove scripts, styles, nav, headers, footers
                for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                    tag.decompose()
                text = str(soup.get_text(separator="\n\n"))
        finally:
            close_fn = getattr(response, "close", None)
            if callable(close_fn):
                close_fn()

        return split_into_chunks(text, source="URL", doc_name=url)
    except IngestionError:
        raise
    except Exception as e:
        logger.error(f"Error ingesting URL {url}: {e}")
        raise IngestionError(f"could not load the URL ({str(e) or type(e).__name__})") from e

def ingest_text(text: str, doc_name: str = "Raw Text Input") -> List[int]:
    """
    Chunks raw text and adds to storage.
    """
    logger.info(f"Ingesting raw text: {doc_name}")
    return split_into_chunks(text, source="TEXT", doc_name=doc_name)
