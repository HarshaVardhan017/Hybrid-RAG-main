import re
import math
import faiss
from rank_bm25 import BM25Okapi
import numpy as np
from typing import List, Dict, Optional

from rag_hybrid.config import EMBEDDING_MODEL_NAME
from rag_hybrid.utils import get_logger
from rag_hybrid.storage import storage

logger = get_logger(__name__)

class PositiveIDFBM25(BM25Okapi):
    """
    BM25Okapi with an IDF that is always positive (the form Lucene uses).
    The library's IDF is zero or negative when only one or two chunks are
    indexed, so chunks containing the query words scored as non-matches.
    """
    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

class Indexer:
    """
    Handles BM25 and FAISS vector indexing.
    Loads the embedding model on first use and caches embeddings per chunk.
    """
    def __init__(self):
        self._encoder = None
        self._embedding_dim: Optional[int] = None

        # BM25 Lexical Index
        self.bm25_index: BM25Okapi = None

        # FAISS Vector Index (Inner Product)
        # We need to normalize embeddings before adding to IndexFlatIP to get Cosine Similarity
        self.vector_index: faiss.IndexFlatIP = None

        # Mapping from index row to global chunk_id
        self.index_to_chunk_id: List[int] = []

        # Local cache for embeddings: chunk_id -> np.ndarray
        self.embedding_cache: Dict[int, np.ndarray] = {}

        # Flag to indicate if we need to rebuild the index
        self.is_built = False

    def _load_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading Embedding Model: {EMBEDDING_MODEL_NAME}")
            self._encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
            self._embedding_dim = self._encoder.get_sentence_embedding_dimension()

    @property
    def encoder(self):
        self._load_encoder()
        return self._encoder

    @property
    def embedding_dim(self) -> int:
        self._load_encoder()
        return self._embedding_dim

    def build_index(self):
        """
        Builds the BM25 and FAISS indices from the document chunks in storage.
        """
        chunks = storage.get_all_chunks()
        if not chunks:
            logger.warning("No chunks found in storage to index.")
            return

        logger.info("Rebuilding indices...")
        
        texts = []
        tokenized_texts = []
        self.index_to_chunk_id = []
        
        embeddings_to_compute = []
        compute_chunk_ids = []
        
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            text = chunk["text"]
            
            self.index_to_chunk_id.append(chunk_id)
            texts.append(text)
            tokenized_texts.append(re.findall(r"\w+", text.lower())) # Lowercased, punctuation-free tokens for BM25
            
            if chunk_id not in self.embedding_cache:
                embeddings_to_compute.append(text)
                compute_chunk_ids.append(chunk_id)

        # 1. Build BM25
        logger.info(f"Building BM25 with {len(tokenized_texts)} documents.")
        self.bm25_index = PositiveIDFBM25(tokenized_texts)
        
        # 2. Compute missing embeddings and cache them
        if embeddings_to_compute:
            logger.info(f"Computing embeddings for {len(embeddings_to_compute)} new chunks.")
            new_embeddings = self.encoder.encode(embeddings_to_compute, convert_to_numpy=True, normalize_embeddings=True)
            for cid, emb in zip(compute_chunk_ids, new_embeddings):
                self.embedding_cache[cid] = emb
        
        # 3. Build FAISS
        logger.info("Building FAISS index.")
        self.vector_index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Collect all embeddings in order
        all_embeddings = np.array([self.embedding_cache[cid] for cid in self.index_to_chunk_id]).astype('float32')
        # Ensure normalization (though the encode method normalizes them, doing it here to be safe)
        faiss.normalize_L2(all_embeddings)
        self.vector_index.add(all_embeddings)
        
        self.is_built = True
        logger.info(f"Indexing complete. Indexed {len(self.index_to_chunk_id)} chunks.")

    def reset(self):
        """
        Drops both indices and the cached embeddings.
        """
        self.bm25_index = None
        self.vector_index = None
        self.index_to_chunk_id = []
        self.embedding_cache.clear()
        self.is_built = False

    def has_index(self) -> bool:
        return self.is_built

# Global indexer instance
indexer = Indexer()
