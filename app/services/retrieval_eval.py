"""Retrieval vs generation error classification (issue #150).

Every completed response logs the facts retrieval actually put in
front of the model (ids and scores, never fact text) in the
``message_completed`` audit metadata, alongside the persisted
answer's message id. A reviewer who knows which fact should have
been used can then classify a wrong answer from that log alone:

- ``retrieval``: an expected fact is absent from the logged facts
  (the right fact was not retrieved, or a wrong fact took its
  place in the budgeted context).
- ``generation``: every expected fact is present in the log and
  the answer is still wrong (the model ignored or misused it).
- ``correct``: the answer is right; the layer question is moot.
- ``unclassified``: the answer is wrong but no expected fact was
  labeled, so the log cannot attribute the failure.

Classification never changes retrieval ranking or the generation
prompt; it only makes the dominant failure layer visible before
either is touched. This module is pure (no DB, no provider) so
the labeled-set proof and the review endpoint share one rule.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

RETRIEVAL_LOG_VERSION = 1

CLASSIFICATIONS = ("correct", "retrieval", "generation", "unclassified")


def retrieved_fact_entry(
    *,
    source: str,
    fact_id: str,
    score: float | int | None,
    rank: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One logged retrieved fact: id and score, never fact text."""
    entry: dict[str, Any] = {
        "source": source,
        "id": str(fact_id),
        "score": round(float(score), 6) if score is not None else None,
        "rank": int(rank),
    }
    if extra:
        entry.update(extra)
    return entry


def build_retrieval_log(
    facts: Iterable[dict[str, Any]],
    *,
    status: str = "completed",
) -> dict[str, Any]:
    """The per-response retrieval log stored in audit metadata."""
    entries = list(facts)
    return {
        "version": RETRIEVAL_LOG_VERSION,
        "status": status,
        "fact_count": len(entries),
        "facts": entries,
    }


def retrieved_fact_ids(metadata: dict[str, Any] | None) -> list[str]:
    """Fact ids from a completion event's metadata, log alone.

    Falls back to the pre-#150 ``memory_ids_injected`` list so
    responses logged before scores existed still classify.
    """
    meta = metadata if isinstance(metadata, dict) else {}
    log = meta.get("retrieval_log")
    if isinstance(log, dict) and isinstance(log.get("facts"), list):
        return [
            str(fact["id"])
            for fact in log["facts"]
            if isinstance(fact, dict) and fact.get("id") is not None
        ]
    legacy = meta.get("memory_ids_injected")
    if isinstance(legacy, list):
        return [str(item) for item in legacy]
    return []


def classify_response(
    *,
    expected_fact_ids: Iterable[str],
    retrieved_ids: Iterable[str],
    answer_correct: bool,
) -> dict[str, Any]:
    """Classify one labeled response from its retrieved ids."""
    expected = [str(item) for item in expected_fact_ids]
    retrieved = [str(item) for item in retrieved_ids]
    present = [item for item in expected if item in retrieved]
    missing = [item for item in expected if item not in retrieved]
    if answer_correct:
        classification = "correct"
    elif not expected:
        classification = "unclassified"
    elif missing:
        classification = "retrieval"
    else:
        classification = "generation"
    return {
        "classification": classification,
        "answer_correct": bool(answer_correct),
        "expected_fact_ids": expected,
        "expected_present": present,
        "expected_missing": missing,
        "retrieved_fact_ids": retrieved,
        "retrieved_count": len(retrieved),
    }


def classify_from_metadata(
    metadata: dict[str, Any] | None,
    *,
    expected_fact_ids: Iterable[str],
    answer_correct: bool,
) -> dict[str, Any]:
    """Classify using only what the completion audit event logged."""
    return classify_response(
        expected_fact_ids=expected_fact_ids,
        retrieved_ids=retrieved_fact_ids(metadata),
        answer_correct=answer_correct,
    )


def summarize_classifications(
    classifications: Iterable[str],
) -> dict[str, Any]:
    """Aggregate counts with the dominant failure layer named."""
    counts = Counter(
        item if item in CLASSIFICATIONS else "unclassified"
        for item in classifications
    )
    retrieval = counts.get("retrieval", 0)
    generation = counts.get("generation", 0)
    if retrieval == 0 and generation == 0:
        dominant = None
    elif retrieval == generation:
        dominant = "tie"
    else:
        dominant = "retrieval" if retrieval > generation else "generation"
    return {
        "total": sum(counts.values()),
        "correct": counts.get("correct", 0),
        "retrieval": retrieval,
        "generation": generation,
        "unclassified": counts.get("unclassified", 0),
        "dominant_failure_layer": dominant,
    }


def summarize_labeled_cases(
    cases: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Classify a labeled set from each case's log alone.

    Each case carries ``metadata`` (the completion audit metadata),
    ``expected_fact_ids`` and ``answer_correct``. Returns the
    per-case classifications plus the aggregate counts.
    """
    results = [
        classify_from_metadata(
            case.get("metadata"),
            expected_fact_ids=case.get("expected_fact_ids") or [],
            answer_correct=bool(case.get("answer_correct")),
        )
        for case in cases
    ]
    return {
        "cases": results,
        "aggregate": summarize_classifications(
            result["classification"] for result in results
        ),
    }


def aggregate_review_metadata(
    review_metadatas: Iterable[dict[str, Any] | None],
    *,
    logged_responses: int = 0,
) -> dict[str, Any]:
    """Aggregate stored review classifications, latest per response.

    Re-reviewing the same response (same ``turn_key``, else same
    ``message_id``) supersedes the earlier classification instead
    of double-counting it. Events are expected in chronological
    order, matching the audit endpoint.
    """
    latest: dict[str, str] = {}
    anonymous = 0
    for metadata in review_metadatas:
        meta = metadata if isinstance(metadata, dict) else {}
        classification = meta.get("classification")
        if classification not in CLASSIFICATIONS:
            continue
        key = meta.get("turn_key") or meta.get("message_id")
        if key:
            latest[str(key)] = classification
        else:
            anonymous += 1
            latest[f"anonymous-{anonymous}"] = classification
    summary = summarize_classifications(latest.values())
    summary["logged_responses"] = logged_responses
    summary["classified_responses"] = summary["total"]
    return summary
