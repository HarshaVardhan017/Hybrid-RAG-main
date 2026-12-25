"""
Evaluates the pipeline modes on HotpotQA.

The paragraphs of all sampled questions go into one index, which is harder than the
official distractor setting, so the scores are not comparable with published ones.

    python -m rag_hybrid.eval --output results/local --backend local
    python -m rag_hybrid.eval --output results/retrieval --retrieval-only
    python -m rag_hybrid.eval --output results/grounding --backend local --verify
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

from rag_hybrid import config
from rag_hybrid.hotpot import load_examples, paragraph_text, exact_match, answer_f1, support_recall
from rag_hybrid.indexing import indexer
from rag_hybrid.ingestion import split_into_chunks
from rag_hybrid.pipeline import run_pipeline, MODES
from rag_hybrid.storage import storage
from rag_hybrid.verifier import CITATION

MAX_ERRORS_IN_A_ROW = 5

def build_index(examples: List[Dict[str, Any]]):
    """Indexes every paragraph of the sampled questions once."""
    storage.clear()
    indexer.embedding_cache.clear()
    seen = set()
    for example in examples:
        for title, sentences in example["paragraphs"].items():
            if title not in seen:
                seen.add(title)
                split_into_chunks(paragraph_text(title, sentences), source="HOTPOT", doc_name=title)
    indexer.build_index()

def run_one(example: Dict[str, Any], mode: str, args) -> Dict[str, Any]:
    """Runs one question in one mode and scores it."""
    result = run_pipeline(
        example["question"], mode, backend=args.backend, generate=not args.retrieval_only,
        verify=args.verify, answer_style="cited" if args.verify else "short",
    )
    titles = [storage.get_chunk(cid)["metadata"]["document_name"] for cid in result.chunk_ids]
    # Retrieving nothing is a failure of the mode, so it is scored rather than skipped
    no_context = mode != "llm_only" and not result.chunk_ids
    record = {
        "id": example["id"], "mode": mode, "question": example["question"],
        "gold": example["answer"], "answer": result.answer, "titles": titles,
        "error": result.error and not no_context,
        "latency_ms": result.timings_ms.get("total"),
    }
    if mode != "llm_only":
        recall = support_recall(titles, example["gold_titles"])
        record["recall"] = recall
        record["full_support"] = float(recall == 1.0)
    if not args.retrieval_only and not args.verify and not record["error"]:
        prediction = "" if no_context else CITATION.sub("", result.answer).strip()
        record["em"] = exact_match(prediction, example["answer"])
        record["f1"] = answer_f1(prediction, example["answer"])
    if result.groundedness is not None:
        record["sentences"] = len(result.groundedness)
        record["entailed"] = sum(r["verdict"] == "Entailed" for r in result.groundedness)
    if result.verification_error:
        record["verification_error"] = result.verification_error
    return record

def summarize(records: List[Dict[str, Any]], modes: List[str]) -> Dict[str, Dict[str, Any]]:
    """Averages per mode. A metric is None if nothing measured it."""
    def mean(rows, key):
        values = [r[key] for r in rows if key in r]
        return sum(values) / len(values) if values else None

    summary = {}
    for mode in modes:
        rows = [r for r in records if r["mode"] == mode]
        sentences = sum(r.get("sentences", 0) for r in rows)
        summary[mode] = {
            "questions": len(rows),
            "errors": sum(r["error"] for r in rows),
            "recall@5": mean(rows, "recall"),
            "full_support@5": mean(rows, "full_support"),
            "answer_em": mean(rows, "em"),
            "answer_f1": mean(rows, "f1"),
            "grounded": sum(r.get("entailed", 0) for r in rows) / sentences if sentences else None,
            "avg_ms": mean(rows, "latency_ms"),
        }
    return summary

def format_table(summary: Dict[str, Dict[str, Any]]) -> str:
    columns = list(next(iter(summary.values())))
    lines = [f"{'mode':<17}" + "".join(f"{c:>16}" for c in columns)]
    for mode, row in summary.items():
        cells = ["-" if v is None else str(v) if isinstance(v, int) else f"{v:.3f}" for v in row.values()]
        lines.append(f"{mode:<17}" + "".join(f"{c:>16}" for c in cells))
    return "\n".join(lines)

def format_markdown_table(summary: Dict[str, Dict[str, Any]]) -> str:
    """Formats the evaluation summary as a GitHub-Flavored Markdown table."""
    if not summary:
        return ""
    columns = list(next(iter(summary.values())))
    header = "| mode | " + " | ".join(columns) + " |"
    sep = "|---|" + "|".join(["---:"] * len(columns)) + "|"
    rows = []
    for mode, row in summary.items():
        cells = ["-" if v is None else str(v) if isinstance(v, int) else f"{v:.3f}" for v in row.values()]
        rows.append(f"| `{mode}` | " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)

def run_settings(args) -> Dict[str, Any]:
    """Everything that changes the results, so that a resumed run cannot mix settings."""
    return {
        "questions": args.questions, "seed": args.seed, "backend": args.backend,
        "retrieval_only": args.retrieval_only, "verify": args.verify,
        "generator": config.LOCAL_MODEL_NAME if args.backend == "local" else config.GEMINI_MODEL_NAME,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": [config.TOP_K_LEXICAL, config.TOP_K_SEMANTIC, config.TOP_K_FUSED, config.TOP_K_RERANK],
    }

def load_finished(output: str, settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Returns the successful records of an earlier run in the same folder."""
    settings_path = os.path.join(output, "settings.json")
    records_path = os.path.join(output, "predictions.jsonl")
    if os.path.exists(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            if json.load(f) != settings:
                sys.exit(f"{output} holds results from different settings. Use another --output folder.")
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)

    records = []
    if os.path.exists(records_path):
        with open(records_path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:  # A line cut off by a disconnect
                    continue
                if not record["error"] and "verification_error" not in record:
                    records.append(record)
    with open(records_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="Folder for results. Rerun with it to resume.")
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--backend", choices=("gemini", "local"), default=config.GENERATOR_BACKEND)
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answer generation")
    parser.add_argument("--verify", action="store_true",
                        help="Measure groundedness of cited answers (no answer EM/F1)")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait after each generated answer")
    args = parser.parse_args()

    if args.retrieval_only and args.verify:
        parser.error("--verify needs generated answers, so it cannot go with --retrieval-only")
    modes = [m for m in args.modes if not (args.retrieval_only and m == "llm_only")]
    if args.verify:
        modes = [m for m in modes if m != "llm_only"]  # Nothing to check against
    if not modes:
        parser.error("No modes left to run")
    if args.backend == "gemini" and not args.retrieval_only and not os.environ.get("GOOGLE_API_KEY"):
        parser.error("Set GOOGLE_API_KEY, or use --backend local or --retrieval-only")

    os.makedirs(args.output, exist_ok=True)
    records = load_finished(args.output, run_settings(args))
    done = {(r["id"], r["mode"]) for r in records}

    examples = load_examples("validation", args.questions, args.seed)
    todo = [(e, m) for e in examples for m in modes if (e["id"], m) not in done]
    if todo:
        build_index(examples)

    errors_in_a_row = 0
    with open(os.path.join(args.output, "predictions.jsonl"), "a", encoding="utf-8") as f:
        for number, (example, mode) in enumerate(todo, 1):
            record = run_one(example, mode, args)
            records.append(record)
            f.write(json.dumps(record) + "\n")
            f.flush()

            errors_in_a_row = errors_in_a_row + 1 if record["error"] else 0
            if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                print(f"Stopping after {MAX_ERRORS_IN_A_ROW} errors in a row: {record['answer']}\n"
                      "Run the same command again to resume.")
                break
            if number % 20 == 0:
                print(f"{number}/{len(todo)} done")
            if args.delay and not args.retrieval_only:
                time.sleep(args.delay)

    ids = {e["id"] for e in examples}
    summary = summarize([r for r in records if r["id"] in ids], modes)
    with open(os.path.join(args.output, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output, "summary.md"), "w", encoding="utf-8") as f:
        f.write(format_markdown_table(summary) + "\n")
    print("\n" + format_table(summary))

if __name__ == "__main__":
    main()
