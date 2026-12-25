"""
Shared test fixtures and lightweight stand-ins so the unit test suite runs fast
and offline without downloading multi-hundred-MB Hugging Face checkpoints.
"""
import hashlib
import math
import os
import re
import sys
import types
from unittest.mock import MagicMock

# Keep unit tests isolated from on-disk persistence unless a test opts in
os.environ.setdefault("RAG_DATA_DIR", "")

import numpy as np
import pytest


# --- Deterministic stand-ins for heavy model / optional libraries ---

class DummyTokenizer:
    """Counts 1 subword token per <=6 chars of a word so multi-token math is exercised."""
    def __call__(self, words, add_special_tokens=False, verbose=False, **kwargs):
        if isinstance(words, str):
            words = [words]
        ids = []
        for w in words:
            n = max(1, math.ceil(len(w) / 6))
            ids.append(list(range(1, n + 1)))
        return {"input_ids": ids}


class DummySentenceTransformer:
    """Deterministic bag-of-words hashed embeddings in R^32."""
    def __init__(self, model_name="", *args, **kwargs):
        self.model_name = model_name
        self._dim = 32

    def get_sentence_embedding_dimension(self):
        return self._dim

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=False, **kwargs):
        vecs = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"\w+", text.lower())
            if not tokens:
                vecs[i, 0] = 1.0
            for tok in tokens:
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self._dim
                vecs[i, idx] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = vecs / norms
        return vecs


class DummyCrossEncoder:
    """Scores (query, doc) pairs by normalized token overlap."""
    def __init__(self, model_name="", *args, **kwargs):
        self.model_name = model_name

    def predict(self, pairs):
        scores = []
        for q, doc in pairs:
            q_words = set(re.findall(r"\w+", q.lower()))
            d_words = set(re.findall(r"\w+", doc.lower()))
            overlap = len(q_words & d_words) / max(1, len(q_words))
            scores.append(float(overlap))
        return np.array(scores, dtype=np.float32)


def _install_faiss_stub_if_missing():
    try:
        import faiss  # noqa: F401
        return
    except ImportError:
        pass

    faiss_mod = types.ModuleType("faiss")

    def normalize_L2(arr):
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr /= norms

    class IndexFlatIP:
        def __init__(self, dim):
            self.dim = dim
            self._vecs = np.empty((0, dim), dtype=np.float32)

        def add(self, vecs):
            self._vecs = np.vstack([self._vecs, np.asarray(vecs, dtype=np.float32)])

        def search(self, queries, top_k):
            q = np.asarray(queries, dtype=np.float32)
            if len(self._vecs) == 0:
                return (
                    np.zeros((len(q), top_k), dtype=np.float32),
                    np.full((len(q), top_k), -1, dtype=np.int64),
                )
            sims = q @ self._vecs.T
            n = sims.shape[1]
            order = np.argsort(-sims, axis=1)[:, : min(top_k, n)]
            out_scores = np.zeros((len(q), top_k), dtype=np.float32)
            out_idx = np.full((len(q), top_k), -1, dtype=np.int64)
            for row_i in range(len(q)):
                k_eff = order.shape[1]
                out_idx[row_i, :k_eff] = order[row_i]
                out_scores[row_i, :k_eff] = sims[row_i, order[row_i]]
            return out_scores, out_idx

    faiss_mod.normalize_L2 = normalize_L2
    faiss_mod.IndexFlatIP = IndexFlatIP
    sys.modules["faiss"] = faiss_mod


def _install_bm25_stub_if_missing():
    try:
        import rank_bm25  # noqa: F401
        return
    except ImportError:
        pass

    bm25_mod = types.ModuleType("rank_bm25")

    class BM25Okapi:
        def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
            self.corpus_size = len(corpus)
            self.k1 = k1
            self.b = b
            self.epsilon = epsilon
            self.doc_freqs = []
            self.doc_len = []
            self.idf = {}
            nd = {}
            total_len = 0
            for doc in corpus:
                self.doc_len.append(len(doc))
                total_len += len(doc)
                frequencies = {}
                for word in doc:
                    frequencies[word] = frequencies.get(word, 0) + 1
                self.doc_freqs.append(frequencies)
                for word in frequencies:
                    nd[word] = nd.get(word, 0) + 1
            self.avgdl = total_len / self.corpus_size if self.corpus_size else 0.0
            self._calc_idf(nd)

        def _calc_idf(self, nd):
            for word, freq in nd.items():
                self.idf[word] = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)

        def get_scores(self, query):
            scores = np.zeros(self.corpus_size, dtype=np.float64)
            for q in query:
                if q not in self.idf:
                    continue
                for i, freqs in enumerate(self.doc_freqs):
                    q_freq = freqs.get(q, 0)
                    if q_freq:
                        denom = q_freq + self.k1 * (1 - self.b + self.b * self.doc_len[i] / max(self.avgdl, 1e-9))
                        scores[i] += self.idf[q] * (q_freq * (self.k1 + 1)) / denom
            return scores

    bm25_mod.BM25Okapi = BM25Okapi
    sys.modules["rank_bm25"] = bm25_mod


def _install_model_and_optional_stubs():
    _install_faiss_stub_if_missing()
    _install_bm25_stub_if_missing()

    # Always prevent import-time Hugging Face model downloads during unit tests
    transformers_mod = types.ModuleType("transformers")
    auto_tok = MagicMock()
    auto_tok.from_pretrained.side_effect = lambda *a, **kw: DummyTokenizer()
    transformers_mod.AutoTokenizer = auto_tok
    transformers_mod.AutoModelForCausalLM = MagicMock()
    transformers_mod.AutoModelForSequenceClassification = MagicMock()
    sys.modules["transformers"] = transformers_mod

    st_mod = types.ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = DummySentenceTransformer
    st_mod.CrossEncoder = DummyCrossEncoder
    sys.modules["sentence_transformers"] = st_mod

    try:
        import pymupdf  # noqa: F401
    except ImportError:
        fake_pymupdf = types.ModuleType("pymupdf")
        fake_pymupdf.__stub__ = True
        fake_pymupdf.open = MagicMock()
        sys.modules["pymupdf"] = fake_pymupdf

    try:
        import bs4  # noqa: F401
    except ImportError:
        fake_bs4 = types.ModuleType("bs4")

        class _MiniTag:
            def __init__(self, html):
                self._html = html

            def __call__(self, tags):
                pattern = r"<(" + "|".join(tags) + r")\b[^>]*>.*?</\1>"
                self._html = re.sub(pattern, "", self._html, flags=re.DOTALL | re.IGNORECASE)
                return []

            def get_text(self, separator="\n"):
                text = re.sub(r"</?(p|div|h[1-6]|li|br)\b[^>]*>", separator, self._html, flags=re.IGNORECASE)
                text = re.sub(r"<[^>]+>", "", text)
                return text

        fake_bs4.BeautifulSoup = lambda content, parser: _MiniTag(
            content.decode("utf-8", errors="ignore") if isinstance(content, (bytes, bytearray)) else str(content)
        )
        sys.modules["bs4"] = fake_bs4

    try:
        import requests  # noqa: F401
    except ImportError:
        fake_requests = types.ModuleType("requests")
        fake_requests.get = MagicMock()
        sys.modules["requests"] = fake_requests

    try:
        from google import genai  # noqa: F401
        from google.genai import types as _genai_types  # noqa: F401
    except ImportError:
        # Minimal stand-in for google-genai; tests patch genai.Client as needed
        google_mod = sys.modules.setdefault("google", types.ModuleType("google"))
        genai_mod = types.ModuleType("google.genai")
        genai_types_mod = types.ModuleType("google.genai.types")

        class GenerateContentConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        genai_types_mod.GenerateContentConfig = GenerateContentConfig
        genai_mod.types = genai_types_mod
        genai_mod.Client = MagicMock()
        google_mod.genai = genai_mod
        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = genai_types_mod


_install_model_and_optional_stubs()


@pytest.fixture(autouse=True)
def clean_knowledge_base():
    """Ensures every test starts with empty storage and reset indices."""
    from rag_hybrid.storage import storage
    from rag_hybrid.indexing import indexer

    storage.clear()
    indexer.reset()
    yield
    storage.clear()
    indexer.reset()
