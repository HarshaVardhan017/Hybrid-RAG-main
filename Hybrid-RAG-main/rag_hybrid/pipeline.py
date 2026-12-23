"""
The query pipeline shared by the Gradio app and evaluation scripts.
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rag_hybrid.indexing import indexer
from rag_hybrid.retrieval import retrieve_lexical, retrieve_semantic
from rag_hybrid.fusion import reciprocal_rank_fusion, weighted_fusion, sort_fused_results
from rag_hybrid.rerank import reranker
from rag_hybrid.generation import generate_answer
from rag_hybrid.config import TOP_K_FUSED, TOP_K_RERANK
from rag_hybrid.utils import get_logger

logger = get_logger(__name__)

MODES = ("llm_only", "bm25", "dense", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank")

class IndexNotBuiltError(RuntimeError):
    """Raised when a retrieval mode is run before any documents are indexed."""

@dataclass
class PipelineResult:
    """
    Output of one pipeline run. A score dict is None if that step did not run.
    """
    mode: str
    answer: Optional[str] = None
    chunk_ids: List[int] = field(default_factory=list)  # Final context, best first
    candidates: List[Tuple[int, float]] = field(default_factory=list)  # Before the final cut
    bm25_scores: Optional[Dict[int, float]] = None
    dense_scores: Optional[Dict[int, float]] = None
    rrf_scores: Optional[Dict[int, float]] = None
    weighted_scores: Optional[Dict[int, float]] = None
    rerank_scores: Optional[Dict[int, float]] = None

def run_pipeline(query: str, mode: str = "hybrid_rerank", *, api_key: Optional[str] = None,
                 alpha: float = 0.5, fusion: str = "rrf", generate: bool = True) -> PipelineResult:
    """
    Runs one query through the selected mode.

    Args:
        query: The user's question.
        mode: One of MODES.
        api_key: Gemini API key. Defaults to the GOOGLE_API_KEY environment variable.
        alpha: Lexical weight for weighted fusion.
        fusion: "rrf" or "weighted". Selects what feeds the reranker in hybrid_rerank.
        generate: Set to False to run retrieval only, without calling Gemini.

    Returns:
        PipelineResult. Every retrieval mode returns at most TOP_K_RERANK chunk_ids.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of: {', '.join(MODES)}")
    if fusion not in ("rrf", "weighted"):
        raise ValueError(f"Unknown fusion '{fusion}'. Expected 'rrf' or 'weighted'")

    logger.info(f"Processing query: {query} (mode={mode}, fusion={fusion}, alpha={alpha})")
    result = PipelineResult(mode=mode)

    context_ids = None  # None tells the generator to answer without context
    if mode != "llm_only":
        if not indexer.has_index():
            raise IndexNotBuiltError("Index not built. Please index some documents first.")
        _retrieve(query, result, alpha, fusion)
        context_ids = result.chunk_ids

    if generate:
        api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        result.answer = generate_answer(api_key, query, context_ids)

    return result

def _retrieve(query: str, result: PipelineResult, alpha: float, fusion: str):
    """Fills in the retrieval fields of result according to its mode."""
    mode = result.mode
    if mode != "dense":
        result.bm25_scores = retrieve_lexical(query)
    if mode != "bm25":
        result.dense_scores = retrieve_semantic(query)

    if mode == "bm25":
        ranked = result.bm25_scores
    elif mode == "dense":
        ranked = result.dense_scores
    else:
        result.rrf_scores = reciprocal_rank_fusion(result.bm25_scores, result.dense_scores)
        result.weighted_scores = weighted_fusion(result.bm25_scores, result.dense_scores, alpha)
        use_weighted = mode == "hybrid_weighted" or (mode == "hybrid_rerank" and fusion == "weighted")
        ranked = result.weighted_scores if use_weighted else result.rrf_scores

    result.candidates = sort_fused_results(ranked, TOP_K_FUSED)
    final = result.candidates[:TOP_K_RERANK]

    if mode == "hybrid_rerank":
        final = reranker.rerank(query, result.candidates)
        result.rerank_scores = dict(final)

    result.chunk_ids = [chunk_id for chunk_id, _ in final]
