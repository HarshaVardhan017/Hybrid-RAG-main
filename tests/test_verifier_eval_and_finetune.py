from unittest.mock import patch
import pytest

from rag_hybrid.ingestion import ingest_text
from rag_hybrid.verifier import split_sentences, GroundednessVerifier, ENTAILED, CONTRADICTED
from rag_hybrid.hotpot import normalize_answer, exact_match, answer_f1, support_recall
from rag_hybrid.make_triplets import triplets_for
from rag_hybrid.finetune import split_triplets, format_markdown_comparison
from rag_hybrid.eval import format_markdown_table


def test_split_sentences_strips_citations_and_markdown():
    raw = (
        "Here are the findings:\n"
        "- **BM25** matches lexical keywords [Chunk ID 1].\n"
        "2. FAISS handles dense embeddings (Chunk IDs: 2, 3)! "
        "RRF merges them without score tuning [4]."
    )
    assert split_sentences(raw) == [
        "BM25 matches lexical keywords.",
        "FAISS handles dense embeddings!",
        "RRF merges them without score tuning.",
    ]


def test_groundedness_verifier_entailment_and_overlap_selection():
    c0 = ingest_text("Paris is the capital city of France.", doc_name="france")
    c1 = ingest_text("Tokyo is the capital city of Japan.", doc_name="japan")
    chunk_ids = c0 + c1

    v = GroundednessVerifier()
    # Sentence 1 entailed by chunk 1; Sentence 2 shares "france"/"capital" with chunk 0 and is contradicted there
    mock_probs = [
        [
            {"entailment": 0.05, "neutral": 0.15, "contradiction": 0.80},
            {"entailment": 0.92, "neutral": 0.05, "contradiction": 0.03},
        ],
        [
            {"entailment": 0.02, "neutral": 0.10, "contradiction": 0.88},
            {"entailment": 0.01, "neutral": 0.90, "contradiction": 0.09},
        ],
    ]
    with patch.object(v, "_predict", side_effect=mock_probs):
        verdicts = v.verify(
            "Tokyo is the capital of Japan. Lyon is the capital city of France.",
            chunk_ids,
        )

    assert len(verdicts) == 2
    assert verdicts[0]["verdict"] == ENTAILED
    assert verdicts[0]["chunk_id"] == chunk_ids[1]
    assert verdicts[1]["verdict"] == CONTRADICTED
    assert verdicts[1]["chunk_id"] == chunk_ids[0]


def test_hotpot_metrics():
    assert normalize_answer("The Eiffel Tower!") == "eiffel tower"
    assert exact_match("The Eiffel Tower", "eiffel tower") == 1.0
    assert answer_f1("yes", "no") == 0.0
    assert answer_f1("new york city", "new york") == pytest.approx(0.8)
    assert support_recall(["DocA", "DocC"], ["DocA", "DocB"]) == pytest.approx(0.5)


def test_make_triplets_and_union_find_leak_free_split():
    example = {
        "question": "Which river flows through the capital of France?",
        "paragraphs": {
            "France": ["Paris is the capital of France.", " It is a major European city."],
            "Paris": ["The Seine river flows through Paris."],
            "Lyon": ["The Rhone river flows through Lyon in France."],
            "Berlin": ["Berlin is the capital of Germany."],
        },
        "support": [("France", 0), ("Paris", 0)],
        "gold_titles": ["France", "Paris"],
    }
    triplets = triplets_for(example)
    assert len(triplets) == 2
    # Distractor "Lyon" shares the most words with the question ("river", "flows", "through", "france")
    assert "Lyon" in triplets[0]["negative"]

    # Build synthetic rows with transitive query/positive overlap and verify zero leakage
    rows = [
        {"query": "q1", "positive": "p_shared", "negative": "n1"},
        {"query": "q2", "positive": "p_shared", "negative": "n2"},
        {"query": "q2", "positive": "p_linked", "negative": "n3"},
    ] + [
        {"query": f"ind_q{i}", "positive": f"ind_p{i}", "negative": f"ind_n{i}"}
        for i in range(12)
    ]
    train, test = split_triplets(rows, test_fraction=0.25, seed=42)
    train_queries = {r["query"] for r in train}
    test_queries = {r["query"] for r in test}
    train_pos = {r["positive"] for r in train}
    test_pos = {r["positive"] for r in test}

    assert train_queries.isdisjoint(test_queries)
    assert train_pos.isdisjoint(test_pos)


def test_markdown_benchmark_formatters():
    summary = {
        "bm25": {"questions": 200, "errors": 0, "recall@5": 0.625, "avg_ms": 4.2},
        "hybrid_rerank": {"questions": 200, "errors": 0, "recall@5": 0.810, "avg_ms": 42.5},
    }
    md = format_markdown_table(summary)
    assert "| mode | questions | errors | recall@5 | avg_ms |" in md
    assert "| `hybrid_rerank` | 200 | 0 | 0.810 | 42.500 |" in md

    comp = format_markdown_comparison({"recall@5": 0.60, "mrr@10": 0.45}, {"recall@5": 0.72, "mrr@10": 0.55})
    assert "| `recall@5` | 0.600 | 0.720 | +0.120 |" in comp
    assert "| `mrr@10` | 0.450 | 0.550 | +0.100 |" in comp
