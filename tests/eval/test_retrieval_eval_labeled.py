"""Labeled-set proof for retrieval vs generation errors (#150).

Declared fixture, not a measurement: the memories, document chunk
and stub answers below are seeded so each failure layer is known
in advance. What runs for real is the retrieval path itself —
memory ranking, the budgeted injection block, document chunk
ranking, the per-response retrieval log — and the classification
is derived from that log alone, exactly as a reviewer would.

Seeded outcome: 7 labeled responses, 2 correct, 3 retrieval
errors, 2 generation errors, dominant layer retrieval.
"""

from datetime import datetime, timedelta, timezone

from app.db.models import Memory
from app.services.documents import rank_chunks
from app.services.memory import build_memory_block, rank_memories_with_scores
from app.services.retrieval_eval import (
    build_retrieval_log,
    retrieved_fact_entry,
    summarize_labeled_cases,
)

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)


def _memory(memory_id, fact, *, entities=None, days_ago=1):
    return Memory(
        id=memory_id,
        user_id="user-1",
        fact=fact,
        category="identity",
        entities=entities or [],
        status="active",
        created_at=NOW - timedelta(days=days_ago),
    )


def _memory_metadata(memories, query, *, budget_tokens=None):
    """Run real memory retrieval and return completion metadata."""
    scored = rank_memories_with_scores(memories, query, now=NOW)
    block = build_memory_block(
        [memory for memory, _score in scored],
        budget_tokens=budget_tokens,
        scores={str(m.id): s for m, s in scored},
    )
    return {"retrieval_log": build_retrieval_log(block.retrieved)}


def test_labeled_set_classifies_from_log_alone():
    home = _memory(
        "mem-home", "User lives in Saquarema", entities=["Saquarema"]
    )
    job = _memory("mem-job", "User works with spreadsheets")
    preference = _memory("mem-pref", "User prefers short answers")
    store = [home, job, preference]

    cases = [
        # Right fact retrieved, stub answer right.
        {
            "metadata": _memory_metadata(store, "Where do I live?"),
            "expected_fact_ids": ["mem-home"],
            "answer_correct": True,
        },
        # Right fact retrieved, stub answer wrong: generation.
        {
            "metadata": _memory_metadata(store, "Where do I live?"),
            "expected_fact_ids": ["mem-home"],
            "answer_correct": False,
        },
        # Expected fact was never stored: retrieval.
        {
            "metadata": _memory_metadata(store, "What is my dog called?"),
            "expected_fact_ids": ["mem-dog"],
            "answer_correct": False,
        },
        # Right fact retrieved, stub answer right.
        {
            "metadata": _memory_metadata(
                store, "What do I work with, spreadsheets?"
            ),
            "expected_fact_ids": ["mem-job"],
            "answer_correct": True,
        },
        # Preference retrieved, stub answer ignores it: generation.
        {
            "metadata": _memory_metadata(
                store, "How should you answer, short answers?"
            ),
            "expected_fact_ids": ["mem-pref"],
            "answer_correct": False,
        },
    ]

    # Budget cut: the expected fact ranks last behind long facts
    # and never enters the injected block: retrieval.
    filler = [
        _memory(
            f"mem-filler-{i}",
            "User mentioned Saquarema " + "and the lagoon " * 12,
            entities=["Saquarema"],
            days_ago=i + 1,
        )
        for i in range(6)
    ]
    cut_metadata = _memory_metadata(
        filler + [preference],
        "Tell me about Saquarema",
        budget_tokens=220,
    )
    logged_ids = [
        fact["id"] for fact in cut_metadata["retrieval_log"]["facts"]
    ]
    assert logged_ids  # some facts entered; the expected one was cut
    assert "mem-pref" not in logged_ids
    cases.append(
        {
            "metadata": cut_metadata,
            "expected_fact_ids": ["mem-pref"],
            "answer_correct": False,
        }
    )

    # Document chunk: the question shares no term with the chunk,
    # so ranking returns nothing for it: retrieval.
    ranked = rank_chunks(
        [("contract.pdf", 3, "The penalty clause sets a fine.", "chunk-9")],
        "What is the delivery deadline?",
    )
    assert ranked == []
    cases.append(
        {
            "metadata": {
                "retrieval_log": build_retrieval_log(
                    retrieved_fact_entry(
                        source="document",
                        fact_id=chunk.chunk_id,
                        score=chunk.score,
                        rank=rank,
                        extra={"page_number": chunk.page_number},
                    )
                    for rank, chunk in enumerate(ranked, start=1)
                )
            },
            "expected_fact_ids": ["chunk-9"],
            "answer_correct": False,
        }
    )

    outcome = summarize_labeled_cases(cases)
    aggregate = outcome["aggregate"]
    assert aggregate["total"] == 7
    assert aggregate["correct"] == 2
    assert aggregate["retrieval"] == 3
    assert aggregate["generation"] == 2
    assert aggregate["unclassified"] == 0
    assert aggregate["dominant_failure_layer"] == "retrieval"
