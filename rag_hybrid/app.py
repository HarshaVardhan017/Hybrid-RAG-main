import inspect
import os
import gradio as gr
import pandas as pd
from typing import List

from rag_hybrid.ingestion import ingest_pdf, ingest_text_file, ingest_url, ingest_text, IngestionError
from rag_hybrid.indexing import indexer
from rag_hybrid.pipeline import run_pipeline, IndexNotBuiltError, MODES
from rag_hybrid.storage import storage
from rag_hybrid.utils import get_logger
from rag_hybrid.config import GENERATOR_BACKEND, LOCAL_MODEL_NAME, PERSIST_DIR

logger = get_logger(__name__)

# --- Persistence & Document Management ---

DOCS_COLUMNS = ["Document", "Source", "Chunks"]

def _persist():
    """Saves chunks and cached embeddings to PERSIST_DIR if configured."""
    if not PERSIST_DIR:
        return
    try:
        storage.save(PERSIST_DIR)
        indexer.save(PERSIST_DIR)
    except Exception as e:
        logger.error(f"Failed to persist knowledge base to {PERSIST_DIR}: {e}")

def _load_persisted():
    """Restores a previously saved knowledge base from PERSIST_DIR on startup."""
    if not PERSIST_DIR:
        return
    try:
        if storage.load(PERSIST_DIR):
            indexer.load(PERSIST_DIR)
            logger.info(f"Restored {len(storage.chunks)} chunks from {PERSIST_DIR}.")
    except Exception as e:
        logger.error(f"Failed to load persisted knowledge base from {PERSIST_DIR}: {e}")

def _documents_table() -> pd.DataFrame:
    rows = [
        {"Document": d["document_name"], "Source": d["source"], "Chunks": d["chunks"]}
        for d in storage.list_documents()
    ]
    return pd.DataFrame(rows, columns=DOCS_COLUMNS)

def _doc_choices() -> List[str]:
    return [d["document_name"] for d in storage.list_documents()]

def _indexing_outputs(status: str):
    choices = _doc_choices()
    return status, _documents_table(), gr.update(choices=choices, value=choices[0] if choices else None)

# --- Indexing Callbacks ---

NO_TEXT = "no text could be extracted"

def _index_status(what: str, chunks_before: int) -> str:
    """Rebuilds and persists the index when new chunks were added (or no index exists yet)."""
    added = len(storage.chunks) - chunks_before
    if not added:
        if not indexer.has_index() and storage.chunks:
            indexer.build_index()
            _persist()
        return "Already indexed: nothing new was added."
    indexer.build_index()
    _persist()
    return f"{what} {added} chunks. Index built."

def handle_index_pdf(files):
    if not files:
        return _indexing_outputs("No files provided.")
    chunks_before = len(storage.chunks)
    read = 0
    problems = []
    for file_obj in files:
        # Gradio passes the path of a temporary copy
        path = getattr(file_obj, "name", file_obj)
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        failed_pages = []
        try:
            if ext in (".txt", ".md"):
                ids = ingest_text_file(path, name)
            else:
                ids = ingest_pdf(path, name, failed_pages)
        except IngestionError as e:
            problems.append(f"{name}: {e}")
            continue
        if failed_pages:
            problems.append(f"{name}: skipped unreadable page(s) {', '.join(map(str, failed_pages))}")
        if ids:
            read += 1
        elif not failed_pages:
            problems.append(f"{name}: {NO_TEXT}")
    status = _index_status(f"Indexed {read} of {len(files)} file(s), resulting in", chunks_before) if read else "Nothing was indexed."
    return _indexing_outputs("\n".join([status] + problems))

def handle_index_text(text: str):
    if not text.strip():
        return _indexing_outputs("Empty text.")
    chunks_before = len(storage.chunks)
    if not ingest_text(text, "Raw Text"):
        return _indexing_outputs(f"Nothing was indexed: {NO_TEXT}.")
    return _indexing_outputs(_index_status("Indexed text into", chunks_before))

def handle_index_url(url: str):
    if not url.strip():
        return _indexing_outputs("Empty URL.")
    chunks_before = len(storage.chunks)
    try:
        ids = ingest_url(url)
    except IngestionError as e:
        return _indexing_outputs(f"Nothing was indexed: {e}.")
    if not ids:
        return _indexing_outputs(f"Nothing was indexed: {NO_TEXT}.")
    return _indexing_outputs(_index_status("Indexed URL into", chunks_before))

def handle_delete_document(doc_name: str):
    if not doc_name:
        return _indexing_outputs("No document selected.")
    removed = storage.remove_document(doc_name)
    if not removed:
        return _indexing_outputs(f"Document '{doc_name}' was not found.")
    if storage.chunks:
        indexer.build_index()
    else:
        indexer.reset()
    _persist()
    return _indexing_outputs(f"Removed '{doc_name}' ({removed} chunks).")

def handle_clear():
    storage.clear()
    indexer.reset()
    _persist()
    return _indexing_outputs("Knowledge base cleared.")

# --- Query Callback ---

TABLE_COLUMNS = ["Chunk ID", "Preview Text", "BM25 Score", "Vector Score", "RRF Score", "Weighted Score", "Cross-Encoder Score", "Final Rank"]

def _score(scores, chunk_id):
    """Table cell for a retrieval score. None if that step did not run."""
    return None if scores is None else round(scores.get(chunk_id, 0.0), 4)

GROUNDING_COLUMNS = ["Sentence", "Verdict", "Confidence", "Chunk ID"]

def _grounding_report(result, verify: bool):
    """Returns the summary line and table for the groundedness check."""
    rows = [
        {"Sentence": r["sentence"], "Verdict": r["verdict"], "Confidence": round(r["score"], 3), "Chunk ID": r["chunk_id"]}
        for r in result.groundedness or []
    ]
    if not verify:
        summary = "Groundedness check is off."
    elif result.error:
        summary = "Not checked: no answer was generated."
    elif result.mode == "llm_only":
        summary = "Not checked: llm_only has no retrieved chunks."
    elif result.verification_error:
        summary = f"Check failed: {result.verification_error}"
    else:
        verdicts = [row["Verdict"] for row in rows]
        summary = (f"{len(rows)} sentences: {verdicts.count('Entailed')} entailed, "
                   f"{verdicts.count('Neutral')} neutral, {verdicts.count('Contradicted')} contradicted.")
    return summary, pd.DataFrame(rows, columns=GROUNDING_COLUMNS)

STAGE_LABELS = [
    ("bm25", "BM25"),
    ("dense", "Dense"),
    ("fusion", "Fusion"),
    ("rerank", "Rerank"),
    ("generation", "Generation"),
    ("verification", "NLI"),
]

def _format_timings(timings_ms: dict) -> str:
    """Formats per-stage latency telemetry as a compact one-line summary."""
    if not timings_ms:
        return ""
    parts = [f"{label}: {timings_ms[key]:.1f} ms" for key, label in STAGE_LABELS if key in timings_ms]
    total = timings_ms.get("total")
    if total is not None:
        return f"Total: {total:.1f} ms" + (f" ({' | '.join(parts)})" if parts else "")
    return " | ".join(parts)

def handle_query(api_key: str, query: str, mode: str, fusion_mode: str, alpha: float,
                 backend: str = GENERATOR_BACKEND, verify: bool = True):
    resolved_key = (
        (api_key or "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
    )
    if backend == "gemini" and not resolved_key:
        return "Error: Please provide a Gemini API Key (or set GOOGLE_API_KEY).", None, "", "", None, ""
        
    if not query.strip():
        return "Please enter a query.", None, "", "", None, ""
        
    fusion = "weighted" if fusion_mode == "Weighted Fusion Mode" else "rrf"
    try:
        result = run_pipeline(query, mode, api_key=resolved_key, alpha=alpha, fusion=fusion,
                              backend=backend, verify=verify)
    except IndexNotBuiltError as e:
        return f"Error: {e}", None, "", "", None, ""
    
    # Visualizer formatting
    # Collect all candidate chunks to show in the table
    table_data = []
    
    # We want to show the final rank for the ones that made the final cut
    final_chunk_ids = result.chunk_ids
    final_rank_map = {cid: rank + 1 for rank, cid in enumerate(final_chunk_ids)}
    rerank_score_map = result.rerank_scores or {}
    
    ordered_candidates = result.candidates
    if rerank_score_map:
        ordered_candidates = sorted(
            result.candidates,
            key=lambda item: (
                0 if item[0] in final_rank_map else 1,
                final_rank_map.get(item[0], 0),
                -rerank_score_map.get(item[0], float("-inf")),
            ),
        )

    for cid, _ in ordered_candidates:
        chunk = storage.get_chunk(cid)
        preview = chunk["text"][:150].replace("\n", " ") + "..." if chunk else "N/A"
        
        row = {
            "Chunk ID": cid,
            "Preview Text": preview,
            "BM25 Score": _score(result.bm25_scores, cid),
            "Vector Score": _score(result.dense_scores, cid),
            "RRF Score": _score(result.rrf_scores, cid),
            "Weighted Score": _score(result.weighted_scores, cid),
            "Cross-Encoder Score": round(rerank_score_map[cid], 4) if cid in rerank_score_map else None,
            "Final Rank": final_rank_map.get(cid, "Dropped")
        }
        table_data.append(row)
        
    df = pd.DataFrame(table_data, columns=TABLE_COLUMNS)
    
    # Format retrieved chunks text to show in UI
    chunks_display = ""
    for cid in final_chunk_ids:
        chunk = storage.get_chunk(cid)
        doc = chunk['metadata'].get('document_name', 'Unknown')
        page = chunk['metadata'].get('page_number', 'N/A')
        chunks_display += f"--- Chunk {cid} (Doc: {doc}, Page: {page}) ---\n{chunk['text']}\n\n"
    
    summary, grounding_df = _grounding_report(result, verify)
    return result.answer, df, chunks_display, summary, grounding_df, _format_timings(result.timings_ms)

# --- UI Setup ---

_load_persisted()

_theme = gr.themes.Soft()
_blocks_kwargs = {"title": "Hybrid RAG Lab"}
try:
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        _blocks_kwargs["theme"] = _theme
except (TypeError, ValueError):
    _blocks_kwargs["theme"] = _theme

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown("# Hybrid RAG Lab")
    gr.Markdown("A production-quality RAG system using BM25, FAISS, Reciprocal Rank Fusion, Cross-Encoder reranking, and Gemini 3.8 Flash.")
    
    with gr.Tabs():
        # TAB 1: Indexing
        with gr.Tab("Indexing"):
            gr.Markdown("### Add Documents to the Knowledge Base")
            
            with gr.Row():
                with gr.Column():
                    pdf_input = gr.File(label="Upload PDF / TXT / MD", file_types=[".pdf", ".txt", ".md"], file_count="multiple")
                    pdf_btn = gr.Button("Index File(s)")
                    
                with gr.Column():
                    text_input = gr.Textbox(label="Raw Text", lines=5)
                    text_btn = gr.Button("Index Text")
                    
                with gr.Column():
                    url_input = gr.Textbox(label="Blog URL")
                    url_btn = gr.Button("Index URL")
                    
            status_output = gr.Textbox(label="Indexing Status", interactive=False)

            gr.Markdown("### Indexed Documents")
            _initial_choices = _doc_choices()
            docs_table = gr.Dataframe(
                value=_documents_table(),
                headers=DOCS_COLUMNS,
                datatype=["str", "str", "number"],
                label="Current Knowledge Base",
                interactive=False,
            )
            with gr.Row():
                doc_selector = gr.Dropdown(
                    choices=_initial_choices,
                    value=_initial_choices[0] if _initial_choices else None,
                    label="Document to remove",
                )
                delete_btn = gr.Button("Remove Document", variant="secondary")
                clear_btn = gr.Button("Clear Knowledge Base", variant="stop")
            
            _index_targets = [status_output, docs_table, doc_selector]
            # One shared queue, so nothing is cleared or rebuilt while another action is using it
            pdf_btn.click(handle_index_pdf, inputs=[pdf_input], outputs=_index_targets, concurrency_id="index")
            text_btn.click(handle_index_text, inputs=[text_input], outputs=_index_targets, concurrency_id="index")
            url_btn.click(handle_index_url, inputs=[url_input], outputs=_index_targets, concurrency_id="index")
            delete_btn.click(handle_delete_document, inputs=[doc_selector], outputs=_index_targets, concurrency_id="index")
            clear_btn.click(handle_clear, outputs=_index_targets, concurrency_id="index")
            
        # TAB 2: Query
        with gr.Tab("Query"):
            with gr.Row():
                api_key_input = gr.Textbox(
                    label="Gemini API Key", 
                    type="password", 
                    placeholder="Leave blank to use GOOGLE_API_KEY from environment",
                    info="Needed for the Gemini backend only (falls back to GOOGLE_API_KEY / GEMINI_API_KEY). Get a key from https://aistudio.google.com/app/apikey"
                )
                
            query_input = gr.Textbox(label="Query", placeholder="What would you like to know?", lines=2)
            
            mode_input = gr.Dropdown(
                choices=list(MODES),
                value="hybrid_rerank",
                label="Pipeline Mode"
            )
            
            with gr.Row():
                backend_input = gr.Radio(
                    choices=[("Gemini", "gemini"), (f"Local ({LOCAL_MODEL_NAME})", "local")],
                    value=GENERATOR_BACKEND,
                    label="Generator Backend"
                )
                verify_input = gr.Checkbox(value=True, label="Check groundedness (NLI)")
            
            with gr.Row():
                fusion_mode = gr.Radio(
                    choices=["RRF Mode", "Weighted Fusion Mode"], 
                    value="RRF Mode", 
                    label="Fusion Mode (used by hybrid_rerank only)"
                )
                alpha_slider = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.5, step=0.1, 
                    label="Hybrid Weight (Alpha) - Lexical Weight",
                    info="1.0 = BM25 Only, 0.0 = Vector Only. Applies to hybrid_weighted, and to hybrid_rerank with Weighted Fusion Mode."
                )
                
            ask_btn = gr.Button("Ask", variant="primary")
            
            gr.Markdown("### Answer")
            answer_output = gr.Textbox(label="Generated Answer", lines=6)
            latency_output = gr.Textbox(label="Stage Latency", interactive=False)
            
            gr.Markdown("### Groundedness Check")
            grounding_summary = gr.Textbox(label="Summary", interactive=False)
            grounding_output = gr.Dataframe(
                headers=GROUNDING_COLUMNS,
                datatype=["str", "str", "number", "number"],
                label="Sentence by Sentence",
                wrap=True
            )
            
            gr.Markdown("### Retrieved Chunks (Top 5)")
            chunks_output = gr.Textbox(label="Source Context", lines=10)
            
            gr.Markdown("### Retrieval Visualizer")
            visualizer_output = gr.Dataframe(
                headers=TABLE_COLUMNS,
                datatype=["number", "str", "number", "number", "number", "number", "number", "str"],
                label="Scoring Breakdown"
            )
            
            ask_btn.click(
                handle_query,
                inputs=[api_key_input, query_input, mode_input, fusion_mode, alpha_slider, backend_input, verify_input],
                outputs=[answer_output, visualizer_output, chunks_output, grounding_summary, grounding_output, latency_output],
                concurrency_id="index"
            )

def main():
    """Console entry point for launching the Gradio web app."""
    if "theme" in _blocks_kwargs:
        demo.launch()
    else:
        demo.launch(theme=_theme)

if __name__ == "__main__":
    main()
