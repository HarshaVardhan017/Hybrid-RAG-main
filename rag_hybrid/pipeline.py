"""
The query pipeline shared by the Gradio app and evaluation scripts.
"""
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from rag_hybrid.indexing import indexer
from rag_hybrid.retrieval import retrieve_lexical, retrieve_semantic
from rag_hybrid.fusion import reciprocal_rank_fusion, weighted_fusion, sort_fused_results
from rag_hybrid.rerank import reranker
from rag_hybrid.generation import generate_answer, GenerationError, BACKENDS, ANSWER_STYLES
from rag_hybrid.verifier import verifier
from rag_hybrid.config import TOP_K_FUSED, TOP_K_RERANK, GENERATOR_BACKEND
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
    error: bool = False  # True if answer holds an error message
    groundedness: Optional[List[Dict[str, Any]]] = None  # One entry per answer sentence
    verification_error: Optional[str] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)  # Per-stage wall-clock latency in ms

def run_pipeline(query: str, mode: str = "hybrid_rerank", *, api_key: Optional[str] = None,
                 alpha: float = 0.5, fusion: str = "rrf", generate: bool = True,
                 backend: str = GENERATOR_BACKEND, verify: bool = False,
                 answer_style: str = "cited") -> PipelineResult:
    """
    Runs one query through the selected mode.

    Args:
        query: The user's question.
        mode: One of MODES.
        api_key: Gemini API key. Defaults to the GOOGLE_API_KEY environment variable.
            Not needed for the local backend.
        alpha: Lexical weight for weighted fusion.
        fusion: "rrf" or "weighted". Selects what feeds the reranker in hybrid_rerank.
        generate: Set to False to run retrieval only, without generating an answer.
        backend: "gemini" or "local".
        verify: Check each answer sentence against the retrieved chunks with NLI.
            Skipped for llm_only, which has no chunks.
        answer_style: "cited" (default) or "short" for the bare answer.

    Returns:
        PipelineResult. Every retrieval mode returns at most TOP_K_RERANK chunk_ids.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of: {', '.join(MODES)}")
    if fusion not in ("rrf", "weighted"):
        raise ValueError(f"Unknown fusion '{fusion}'. Expected 'rrf' or 'weighted'")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Expected one of: {', '.join(BACKENDS)}")

    if answer_style not in ANSWER_STYLES:
        raise ValueError(f"Unknown answer_style '{answer_style}'. Expected one of: {', '.join(ANSWER_STYLES)}")

    logger.info(f"Processing query: {query} (mode={mode}, fusion={fusion}, alpha={alpha}, backend={backend})")
    t_total_start = time.perf_counter()
    result = PipelineResult(mode=mode)

    context_ids = None  # None tells the generator to answer without context
    if mode != "llm_only":
        if not indexer.has_index():
            raise IndexNotBuiltError("Index not built. Please index some documents first.")
        _retrieve(query, result, alpha, fusion)
        context_ids = result.chunk_ids

    if generate:
        api_key = (
            (api_key or "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
        )
        t_gen = time.perf_counter()
        try:
            result.answer = generate_answer(api_key, query, context_ids, backend, answer_style)
        except GenerationError as e:
            result.answer = str(e)
            result.error = True
        result.timings_ms["generation"] = round((time.perf_counter() - t_gen) * 1000.0, 2)

        if verify and context_ids and not result.error:
            t_ver = time.perf_counter()
            try:
                result.groundedness = verifier.verify(result.answer, context_ids)
            except Exception as e:  # Keep the answer even if the check fails
                logger.error(f"Groundedness check failed: {e}")
                result.verification_error = str(e)
            result.timings_ms["verification"] = round((time.perf_counter() - t_ver) * 1000.0, 2)

    result.timings_ms["total"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    return result

def _retrieve(query: str, result: PipelineResult, alpha: float, fusion: str):
    """Fills in the retrieval fields and stage timings of result according to its mode."""
    mode = result.mode
    if mode != "dense":
        t0 = time.perf_counter()
        result.bm25_scores = retrieve_lexical(query)
        result.timings_ms["bm25"] = round((time.perf_counter() - t0) * 1000.0, 2)
    if mode != "bm25":
        t0 = time.perf_counter()
        result.dense_scores = retrieve_semantic(query)
        result.timings_ms["dense"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if mode == "bm25":
        ranked = result.bm25_scores
    elif mode == "dense":
        ranked = result.dense_scores
    else:
        t0 = time.perf_counter()
        result.rrf_scores = reciprocal_rank_fusion(result.bm25_scores, result.dense_scores)
        result.weighted_scores = weighted_fusion(result.bm25_scores, result.dense_scores, alpha)
        use_weighted = mode == "hybrid_weighted" or (mode == "hybrid_rerank" and fusion == "weighted")
        ranked = result.weighted_scores if use_weighted else result.rrf_scores
        result.timings_ms["fusion"] = round((time.perf_counter() - t0) * 1000.0, 2)

    result.candidates = sort_fused_results(ranked, TOP_K_FUSED)
    final = result.candidates[:TOP_K_RERANK]

    if mode == "hybrid_rerank":
        t0 = time.perf_counter()
        reranked = reranker.rerank(query, result.candidates, top_k=None)
        result.timings_ms["rerank"] = round((time.perf_counter() - t0) * 1000.0, 2)
        result.rerank_scores = dict(reranked)
        final = reranked[:TOP_K_RERANK]

    result.chunk_ids = [chunk_id for chunk_id, _ in final]
