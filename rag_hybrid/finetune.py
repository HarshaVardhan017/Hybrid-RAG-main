"""
Fine-tunes the bi-encoder on (query, positive, negative) triplets and compares it
with the zero-shot model on a held-out split.

    pip install -r requirements-finetune.txt
    python -m rag_hybrid.finetune --data triplets.jsonl --output models/minilm-finetuned
"""
import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np

from rag_hybrid.config import EMBEDDING_MODEL_NAME
from rag_hybrid.utils import get_logger

logger = get_logger(__name__)

FIELDS = ("query", "positive", "negative")

def load_triplets(path: str) -> List[Dict[str, str]]:
    """Reads a JSONL file with one {"query", "positive", "negative"} object per line."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in FIELDS:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{path} line {line_number}: '{key}' is missing or empty")
            rows.append({key: row[key].strip() for key in FIELDS})
    return rows

def split_triplets(rows: List[Dict[str, str]], test_fraction: float, seed: int) -> Tuple[list, list]:
    """
    Splits into (train, test). Rows that share a query or a positive chunk stay on
    the same side, so neither test queries nor test positives are trained on.
    """
    parent: Dict[tuple, tuple] = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row in rows:
        parent[root(("query", row["query"]))] = root(("positive", row["positive"]))

    groups: Dict[tuple, list] = {}
    for row in rows:
        groups.setdefault(root(("query", row["query"])), []).append(row)
    keys = list(groups)
    random.Random(seed).shuffle(keys)

    train, test = [], []
    for key in keys:
        (test if len(test) < test_fraction * len(rows) else train).extend(groups[key])
    if not train or not test:
        raise ValueError("Need more unrelated queries to make a train and test split.")
    return train, test

def evaluate(model, test_rows: List[Dict[str, str]], corpus: List[str]) -> Dict[str, float]:
    """
    Ranks every chunk in the corpus for each test query.

    Returns recall@1, recall@5, mrr@10, and triplet_accuracy (how often the positive
    scores above that row's hard negative).
    """
    position = {text: i for i, text in enumerate(corpus)}
    queries = model.encode([r["query"] for r in test_rows], normalize_embeddings=True)
    chunks = model.encode(corpus, normalize_embeddings=True)
    similarity = np.asarray(queries) @ np.asarray(chunks).T

    ranks, wins = [], []
    for row, scores in zip(test_rows, similarity):
        positive = scores[position[row["positive"]]]
        ranks.append(int((scores >= positive).sum()))  # Ties count against the model
        wins.append(positive > scores[position[row["negative"]]])
    ranks = np.array(ranks)

    return {
        "recall@1": float(np.mean(ranks <= 1)),
        "recall@5": float(np.mean(ranks <= 5)),
        "mrr@10": float(np.mean(np.where(ranks <= 10, 1.0 / ranks, 0.0))),
        "triplet_accuracy": float(np.mean(wins)),
    }

def train(model, train_rows: List[Dict[str, str]], output_dir: str, epochs: int, batch_size: int,
          learning_rate: float, seed: int):
    """Trains with MultipleNegativesRankingLoss, using each row's negative as a hard negative."""
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses

    dataset = Dataset.from_dict({
        "anchor": [r["query"] for r in train_rows],
        "positive": [r["positive"] for r in train_rows],
        "negative": [r["negative"] for r in train_rows],
    })
    args = SentenceTransformerTrainingArguments(
        output_dir=os.path.join(output_dir, "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        batch_sampler="no_duplicates",  # A repeated chunk must not act as its own negative
        save_strategy="no",
        logging_steps=5,
        report_to="none",
        seed=seed,
    )
    SentenceTransformerTrainer(
        model=model, args=args, train_dataset=dataset,
        loss=losses.MultipleNegativesRankingLoss(model),
    ).train()

def format_markdown_comparison(before: Dict[str, float], after: Dict[str, float]) -> str:
    """Formats zero-shot vs fine-tuned retrieval metrics as a Markdown table."""
    lines = [
        "| metric | zero-shot | fine-tuned | delta |",
        "|---|---:|---:|---:|",
    ]
    for key in before:
        delta = after[key] - before[key]
        lines.append(f"| `{key}` | {before[key]:.3f} | {after[key]:.3f} | {delta:+.3f} |")
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="JSONL file of triplets")
    parser.add_argument("--output", required=True, help="Folder for the fine-tuned model")
    parser.add_argument("--base-model", default=EMBEDDING_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    rows = load_triplets(args.data)
    train_rows, test_rows = split_triplets(rows, args.test_fraction, args.seed)
    corpus = list(dict.fromkeys(r[key] for r in rows for key in ("positive", "negative")))
    logger.info(f"{len(train_rows)} training rows, {len(test_rows)} test rows, {len(corpus)} chunks")

    model = SentenceTransformer(args.base_model)
    before = evaluate(model, test_rows, corpus)
    train(model, train_rows, args.output, args.epochs, args.batch_size, args.learning_rate, args.seed)
    model.save_pretrained(args.output)
    after = evaluate(model, test_rows, corpus)

    report = {"base_model": args.base_model, "train_rows": len(train_rows), "test_rows": len(test_rows),
              "corpus_chunks": len(corpus), "zero_shot": before, "fine_tuned": after}
    with open(os.path.join(args.output, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.output, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(format_markdown_comparison(before, after) + "\n")

    print(f"\n{'metric':<18}{'zero-shot':>10}{'fine-tuned':>12}")
    for key in before:
        print(f"{key:<18}{before[key]:>10.3f}{after[key]:>12.3f}")

if __name__ == "__main__":
    main()
