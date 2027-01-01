"""Unit tests for retrieval vs generation classification (#150).

The rule under test: a wrong answer whose expected fact is in the
logged retrieved facts is a generation error; a wrong answer whose
expected fact is absent from the log is a retrieval error. The log
alone decides — no fact text, no re-running retrieval.
"""

from datetime import datetime, timedelta, timezone

from app.db.models import AuditEvent, Memory
from app.services.audit import reconstruct_flow
from app.services.memory import build_memory_block, rank_memories_with_scores
from app.services.retrieval_eval import (
    aggregate_review_metadata,
    build_retrieval_log,
    classify_from_metadata,
    retrieved_fact_entry,
    summarize_classifications,
    summarize_labeled_cases,
)

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)


def _metadata(*fact_ids):
    return {
        "turn_key": "turn-1",
        "message_id": "msg-1",
        "retrieval_log": build_retrieval_log(
            retrieved_fact_entry(
                source="memory", fact_id=fact_id, score=0.5, rank=rank
            )
            for rank, fact_id in enumerate(fact_ids, start=1)
        ),
    }


def test_wrong_answer_with_expected_fact_logged_is_generation():
    result = classify_from_metadata(
        _metadata("mem-home", "mem-job"),
        expected_fact_ids=["mem-home"],
        answer_correct=False,
    )
    assert result["classification"] == "generation"
    assert result["expected_present"] == ["mem-home"]
    assert result["expected_missing"] == []


def test_wrong_answer_without_expected_fact_is_retrieval():
    result = classify_from_metadata(
        _metadata("mem-job"),
        expected_fact_ids=["mem-home"],
        answer_correct=False,
    )
    assert result["classification"] == "retrieval"
    assert result["expected_missing"] == ["mem-home"]


def test_empty_log_is_retrieval_evidence_not_missing_data():
    result = classify_from_metadata(
        _metadata(),
        expected_fact_ids=["mem-home"],
        answer_correct=False,
    )
    assert result["classification"] == "retrieval"
    assert result["retrieved_count"] == 0


def test_correct_answer_and_unlabeled_wrong_answer():
    correct = classify_from_metadata(
        _metadata("mem-home"),
        expected_fact_ids=["mem-home"],
        answer_correct=True,
    )
    assert correct["classification"] == "correct"
    unlabeled = classify_from_metadata(
        _metadata("mem-home"),
        expected_fact_ids=[],
        answer_correct=False,
    )
    assert unlabeled["classification"] == "unclassified"


def test_legacy_memory_ids_still_classify():
    # Responses logged before #150 carry ids without scores.
    result = classify_from_metadata(
        {"memory_ids_injected": ["mem-home"]},
        expected_fact_ids=["mem-home"],
        answer_correct=False,
    )
    assert result["classification"] == "generation"


def test_aggregate_names_dominant_failure_layer():
    summary = summarize_classifications(
        ["retrieval", "retrieval", "generation", "correct"]
    )
    assert summary["total"] == 4
    assert summary["retrieval"] == 2
    assert summary["generation"] == 1
    assert summary["dominant_failure_layer"] == "retrieval"
    tie = summarize_classifications(["retrieval", "generation"])
    assert tie["dominant_failure_layer"] == "tie"
    none = summarize_classifications(["correct"])
    assert none["dominant_failure_layer"] is None


def test_labeled_set_summary_counts_from_log_alone():
    outcome = summarize_labeled_cases(
        [
            {
                "metadata": _metadata("mem-home"),
                "expected_fact_ids": ["mem-home"],
                "answer_correct": True,
            },
            {
                "metadata": _metadata("mem-job"),
                "expected_fact_ids": ["mem-home"],
                "answer_correct": False,
            },
            {
                "metadata": _metadata("mem-home"),
                "expected_fact_ids": ["mem-home"],
                "answer_correct": False,
            },
        ]
    )
    assert outcome["aggregate"]["total"] == 3
    assert outcome["aggregate"]["correct"] == 1
    assert outcome["aggregate"]["retrieval"] == 1
    assert outcome["aggregate"]["generation"] == 1


def test_re_review_supersedes_in_aggregate():
    summary = aggregate_review_metadata(
        [
            {"turn_key": "t1", "classification": "retrieval"},
            {"turn_key": "t1", "classification": "generation"},
            {"turn_key": "t2", "classification": "generation"},
        ],
        logged_responses=5,
    )
    assert summary["total"] == 2
    assert summary["retrieval"] == 0
    assert summary["generation"] == 2
    assert summary["logged_responses"] == 5
    assert summary["dominant_failure_layer"] == "generation"


def _memory(memory_id, fact, *, entities=None):
    return Memory(
        id=memory_id,
        user_id="user-1",
        fact=fact,
        category="identity",
        entities=entities or [],
        status="active",
        created_at=NOW - timedelta(days=1),
    )


def test_memory_block_reports_retrieved_ids_and_scores():
    home = _memory(
        "mem-home", "User lives in Saquarema", entities=["Saquarema"]
    )
    job = _memory("mem-job", "User works with spreadsheets")
    scored = rank_memories_with_scores(
        [job, home], "Where do I live in Saquarema?", now=NOW
    )
    assert scored[0][0] is home
    assert scored[0][1] > scored[1][1]

    block = build_memory_block(
        [memory for memory, _score in scored],
        scores={str(m.id): s for m, s in scored},
    )
    assert block.memory_ids[0] == "mem-home"
    first = block.retrieved[0]
    assert first["source"] == "memory"
    assert first["id"] == "mem-home"
    assert first["rank"] == 1
    assert first["score"] == round(scored[0][1], 6)
    # Provenance without copying user data into the audit log.
    assert "fact_sha256" in first
    assert "Saquarema" not in str(block.retrieved)


def test_reconstruction_surfaces_retrieval_eval_counts():
    def event(name, metadata=None):
        return AuditEvent(
            event_name=name,
            status="succeeded",
            correlation_id="corr-1",
            created_at=NOW,
            event_metadata=metadata,
        )

    flow = reconstruct_flow(
        [
            event("message_sent", {"message_id": "m1"}),
            event("message_completed", _metadata("mem-home")),
            event(
                "response_classified",
                {"turn_key": "turn-1", "classification": "generation"},
            ),
        ]
    )
    assert flow["retrieval_eval"]["logged_responses"] == 1
    assert flow["retrieval_eval"]["generation"] == 1
    assert flow["retrieval_eval"]["dominant_failure_layer"] == "generation"
    assert "response_classified" in flow["taxonomy_present"]
