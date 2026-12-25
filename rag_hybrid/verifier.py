"""
Groundedness check: tests each sentence of an answer against the retrieved chunks
with a natural language inference (NLI) model.
"""
import re
from typing import Any, Dict, List

from rag_hybrid.config import NLI_MODEL_NAME, NLI_DEVICE
from rag_hybrid.utils import get_logger
from rag_hybrid.storage import storage

logger = get_logger(__name__)

ENTAILED = "Entailed"
NEUTRAL = "Neutral"
CONTRADICTED = "Contradicted"

# Matches citations such as [Chunk ID 3], (Chunk IDs: 1, 2) and [4]
CITATION = re.compile(
    r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]"
    r"|[\[(]\s*chunks?(?:\s+ids?)?\s*:?\s*\d+(?:\s*(?:,|and|&)\s*(?:chunks?(?:\s+ids?)?\s*:?\s*)?\d+)*\s*[\])]",
    re.IGNORECASE,
)

def split_sentences(answer: str) -> List[str]:
    """
    Splits an answer into sentences, dropping citations, markdown markers and
    lead-ins that end with a colon.
    """
    sentences = []
    for line in CITATION.sub("", answer).split("\n"):
        line = re.sub(r"^\s*(?:[-*\u2022]\s+|\d+[.)]\s+|#+\s*)", "", line).replace("**", "")
        for part in re.split(r"(?<=[.!?])\s+", line):
            part = re.sub(r"\s+([.,;:!?])", r"\1", part).strip()
            if re.search(r"[^\W\d_]", part) and not part.endswith(":"):
                sentences.append(part)
    return sentences

def _words(text: str) -> set:
    return {word for word in re.findall(r"\w+", text.lower()) if len(word) > 3}

class GroundednessVerifier:
    """
    NLI model with the chunk as premise and the answer sentence as hypothesis.
    Loaded on first use.
    """
    def __init__(self):
        self.model = None
        self.tokenizer = None

    def _load(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info(f"Loading NLI model: {NLI_MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).to(NLI_DEVICE).eval()
        self.tokenizer, self.model = tokenizer, model

    def _predict(self, premises: List[str], hypothesis: str) -> List[Dict[str, float]]:
        """Returns the label probabilities for each premise."""
        import torch

        if self.model is None:
            self._load()

        features = self.tokenizer(
            premises, [hypothesis] * len(premises),
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        ).to(NLI_DEVICE)
        with torch.no_grad():
            probabilities = self.model(**features).logits.softmax(dim=-1).tolist()

        labels = self.model.config.id2label
        return [{labels[i].lower(): p for i, p in enumerate(row)} for row in probabilities]

    def verify(self, answer: str, chunk_ids: List[int]) -> List[Dict[str, Any]]:
        """
        Labels each sentence of the answer.

        A sentence is Entailed if any chunk entails it. Otherwise it is judged
        against the chunk sharing the most words with it, because NLI models often
        report "contradiction" for text that is merely unrelated.

        Returns:
            One dict per sentence: sentence, verdict, score, chunk_id.
        """
        chunks = [(cid, storage.get_chunk(cid)) for cid in chunk_ids]
        chunks = [(cid, chunk["text"]) for cid, chunk in chunks if chunk]
        if not chunks:
            return []

        results = []
        for sentence in split_sentences(answer):
            probs = self._predict([text for _, text in chunks], sentence)
            entailing = [i for i, p in enumerate(probs) if max(p, key=p.get) == "entailment"]

            if entailing:
                best = max(entailing, key=lambda i: probs[i]["entailment"])
                verdict, label = ENTAILED, "entailment"
            else:
                words = _words(sentence)
                best = max(range(len(chunks)), key=lambda i: len(words & _words(chunks[i][1])))
                if max(probs[best], key=probs[best].get) == "contradiction":
                    verdict, label = CONTRADICTED, "contradiction"
                else:
                    verdict, label = NEUTRAL, "neutral"

            results.append({
                "sentence": sentence,
                "verdict": verdict,
                "score": probs[best][label],
                "chunk_id": chunks[best][0],
            })
        return results

# Global verifier instance (the model itself loads on first use)
verifier = GroundednessVerifier()
