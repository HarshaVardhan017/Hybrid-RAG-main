"""
HotpotQA (distractor setting): loading and scoring.

Data: https://hotpotqa.github.io/ (CC BY-SA 4.0), loaded from the Hugging Face Hub.
Answer scoring follows the official hotpot_evaluate_v1.py.
"""
import random
import re
import string
from collections import Counter
from typing import Any, Dict, List

DATASET = "hotpotqa/hotpot_qa"

def to_example(row: Dict[str, Any]) -> Dict[str, Any]:
    """Converts a Hub row into the fields used here."""
    context, facts = row["context"], row["supporting_facts"]
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "paragraphs": dict(zip(context["title"], context["sentences"])),
        "support": list(zip(facts["title"], facts["sent_id"])),
        "gold_titles": sorted(set(facts["title"])),
    }

def load_examples(split: str, n: int, seed: int) -> List[Dict[str, Any]]:
    """A random sample of n questions from "train" or "validation"."""
    from datasets import load_dataset

    data = load_dataset(DATASET, "distractor", split=split)
    indices = random.Random(seed).sample(range(len(data)), min(n, len(data)))
    return [to_example(data[i]) for i in indices]

def paragraph_text(title: str, sentences: List[str]) -> str:
    return f"{title}. {''.join(sentences).strip()}"

def normalize_answer(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())

def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))

def answer_f1(prediction: str, gold: str) -> float:
    prediction, gold = normalize_answer(prediction), normalize_answer(gold)
    special = ("yes", "no", "noanswer")
    if prediction != gold and (prediction in special or gold in special):
        return 0.0
    predicted, expected = prediction.split(), gold.split()
    same = sum((Counter(predicted) & Counter(expected)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(predicted), same / len(expected)
    return 2 * precision * recall / (precision + recall)

def support_recall(retrieved_titles: List[str], gold_titles: List[str]) -> float:
    """Share of the needed paragraphs that were retrieved."""
    return len(set(retrieved_titles) & set(gold_titles)) / len(gold_titles)
