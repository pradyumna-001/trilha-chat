"""Integration tests for response review classification (#150).

A completed response carries its retrieval log in audit metadata;
the owner labels the expected fact and answer correctness, and
the classification (retrieval vs generation) is derived from the
log, stored as an audit event, and aggregated.
"""

import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.core.security import create_access_token
from app.db.models import AuditEvent, Conversation, User
from app.db.session import get_db
from app.main import app
from app.services.retrieval_eval import build_retrieval_log, retrieved_fact_entry


async def _make_user(db_session, tag):
    user = User(
        email=f"retrieval-eval-{tag}-{uuid.uuid4().hex[:8]}@example.com",
        password_hash="x",
        is_active=True,
    )
    db_session.add(user)
    await db_session.flush()
    await db_session.refresh(user)
    return user


def _completion(conversation_id, user_id, turn_key, *fact_ids):
    return AuditEvent(
        event_name="message_completed",
        user_id=user_id,
        conversation_id=conversation_id,
        correlation_id=f"corr-{turn_key}",
        status="succeeded",
        event_metadata={
            "turn_key": turn_key,
            "message_id": f"msg-{turn_key}",
            "response_chars": 42,
            "retrieval_log": build_retrieval_log(
                retrieved_fact_entry(
                    source="memory", fact_id=fact_id, score=0.9, rank=rank
                )
                for rank, fact_id in enumerate(fact_ids, start=1)
            ),
        },
    )


async def _request(db_session, user, method, path, json=None):
    async def _gen():
        yield db_session

    app.dependency_overrides[get_db] = _gen
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.request(
                method,
                path,
                json=json,
                headers={
                    "Authorization": (
                        f"Bearer {create_access_token({'sub': str(user.id)})}"
                    )
                },
            )
    finally:
        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_review_classifies_and_aggregates(db_session):
    owner = await _make_user(db_session, "owner")
    other = await _make_user(db_session, "other")
    conv = Conversation(user_id=str(owner.id))
    db_session.add(conv)
    await db_session.flush()
    db_session.add_all(
        [
            _completion(str(conv.id), str(owner.id), "t1", "mem-home"),
            _completion(str(conv.id), str(owner.id), "t2", "mem-job"),
        ]
    )
    await db_session.flush()

    # Right fact was logged, answer wrong: generation.
    res = await _request(
        db_session,
        owner,
        "POST",
        f"/api/conversations/{conv.id}/audit/reviews",
        json={
            "turn_key": "t1",
            "expected_fact_ids": ["mem-home"],
            "answer_correct": False,
        },
    )
    assert res.status_code == 200, res.text
    assert res.json()["classification"] == "generation"
    assert res.json()["aggregate"]["generation"] == 1
    assert res.json()["aggregate"]["logged_responses"] == 2

    # Expected fact absent from the log: retrieval.
    res = await _request(
        db_session,
        owner,
        "POST",
        f"/api/conversations/{conv.id}/audit/reviews",
        json={
            "message_id": "msg-t2",
            "expected_fact_ids": ["mem-home"],
            "answer_correct": False,
        },
    )
    assert res.status_code == 200, res.text
    assert res.json()["classification"] == "retrieval"

    res = await _request(
        db_session,
        owner,
        "GET",
        f"/api/conversations/{conv.id}/audit/retrieval-eval",
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["logged_responses"] == 2
    assert body["classified_responses"] == 2
    assert body["retrieval"] == 1
    assert body["generation"] == 1
    assert body["dominant_failure_layer"] == "tie"

    # The classification is an audit event, not just a response.
    events = await db_session.execute(
        select(AuditEvent).where(
            AuditEvent.conversation_id == str(conv.id),
            AuditEvent.event_name == "response_classified",
        )
    )
    assert len(events.scalars().all()) == 2

    # Non-owner and unknown response stay indistinguishable 404s.
    res = await _request(
        db_session,
        other,
        "GET",
        f"/api/conversations/{conv.id}/audit/retrieval-eval",
    )
    assert res.status_code == 404
    res = await _request(
        db_session,
        owner,
        "POST",
        f"/api/conversations/{conv.id}/audit/reviews",
        json={
            "turn_key": "missing",
            "expected_fact_ids": ["mem-home"],
            "answer_correct": False,
        },
    )
    assert res.status_code == 404
