"""
Builds training triplets for finetune.py from the HotpotQA training split.

    python -m rag_hybrid.make_triplets --output triplets.jsonl

positive: a chunk of a paragraph that holds a supporting fact.
negative: a chunk of another paragraph given with the same question, choosing the one
that shares the most words with the question.
"""
import argparse
import json
import re
from typing import Any, Dict, List

from rag_hybrid.hotpot import load_examples, paragraph_text
from rag_hybrid.ingestion import chunk_text

def _words(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))

def _best_chunk(title: str, sentences: List[str], target: str) -> str:
    """The chunk of a paragraph, as the app would cut it, that best matches target."""
    wanted = _words(target)
    return max(chunk_text(paragraph_text(title, sentences)), key=lambda c: len(wanted & _words(c)))

def triplets_for(example: Dict[str, Any]) -> List[Dict[str, str]]:
    paragraphs, question = example["paragraphs"], example["question"]
    others = [_best_chunk(t, s, question) for t, s in paragraphs.items() if t not in example["gold_titles"]]
    if not others:
        return []
    negative = max(others, key=lambda c: len(_words(question) & _words(c)))

    rows = []
    for title in example["gold_titles"]:
        if title not in paragraphs:
            continue
        sentences = paragraphs[title]
        facts = " ".join(sentences[i] for t, i in example["support"] if t == title and 0 <= i < len(sentences))
        rows.append({"query": question, "positive": _best_chunk(title, sentences, facts or question),
                     "negative": negative})
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="JSONL file to write")
    parser.add_argument("--questions", type=int, default=150, help="Each gives about two triplets")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [row for example in load_examples("train", args.questions, args.seed) for row in triplets_for(example)]
    with open(args.output, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"Wrote {len(rows)} triplets to {args.output}")

if __name__ == "__main__":
    main()
