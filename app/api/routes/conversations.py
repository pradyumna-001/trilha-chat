"""Conversation list routes.

``GET /conversations`` — list the current user's conversations,
most recent first. Mounted under ``/api`` in ``app/main.py``.

``DELETE /conversations/{id}`` — hard-delete a conversation owned by the current user.

Requires authentication (JWT bearer, ``get_current_manager``).
A user only ever sees their own conversations.
"""

from __future__ import annotations

from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_manager
from app.db.models import AuditEvent, Conversation, Message, Share
from app.db.session import get_db
from app.services.audit import reconstruct_flow
from app.services.retrieval_eval import (
    aggregate_review_metadata,
    classify_from_metadata,
)

router = APIRouter(prefix="/conversations", tags=["conversations"])


class ConversationOut(BaseModel):
    id: str
    title: str | None = None
    title_source: str | None = None
    updated_at: datetime


class ConversationIn(BaseModel):
    title: str | None = None


class ConversationTitleIn(BaseModel):
    title: str


class AuditEventOut(BaseModel):
    id: str
    event_name: str
    status: str
    tool_name: str | None = None
    model: str | None = None
    tokens_used: int | None = None
    cost_cents: int | None = None
    latency_ms: int | None = None
    error_message: str | None = None
    error_code: str | None = None
    # Structured per-event diagnostics (e.g. title-generation reason,
    # finish_reason, per-attempt summaries). Without this the audit
    # panel could show that titling failed but never why (issue #99).
    event_metadata: dict | None = None
    correlation_id: str
    created_at: datetime


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_conversation(
    body: ConversationIn,
    request: Request,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Create a new empty conversation owned by the current user.

    Returns ``201`` with ``{id, title, created_at}``. Emits
    ``conversation_created`` audit event in the same transaction so the
    share link and history are auditable from creation. ``user_id`` is
    taken from the JWT ``sub`` (never the request body), so one user
    cannot create a conversation that leaks into another user's list.
    """
    correlation_id = getattr(request.state, "correlation_id", None)
    conv = Conversation(
        user_id=str(current_user.id),
        title=body.title,
        title_source="manual" if body.title else "provisional",
    )
    db.add(conv)
    await db.flush()
    await db.refresh(conv)

    db.add(
        AuditEvent(
            event_name="conversation_created",
            user_id=str(current_user.id),
            conversation_id=str(conv.id),
            correlation_id=correlation_id or "",
            status="succeeded",
        )
    )
    await db.commit()

    return {
        "id": str(conv.id),
        "title": conv.title,
        "title_source": conv.title_source,
        "created_at": conv.created_at,
    }


@router.get("", response_model=List[ConversationOut])
async def list_conversations(
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """List the current user's conversations, most recent first.

    Returns ``200`` with a list of ``{id, title, updated_at}``.
    Returns ``401`` when no valid bearer token is present
    (handled by ``get_current_manager``).
    Returns an empty list when the user has no conversations.
    """
    user_id = str(current_user.id)
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .where(Conversation.is_archived == False)  # noqa: E712 — SQLAlchemy boolean comparison
        .order_by(Conversation.updated_at.desc())
    )
    conversations = result.scalars().all()
    return [
        ConversationOut(
            id=str(conv.id),
            title=conv.title,
            title_source=conv.title_source,
            updated_at=conv.updated_at,
        )
        for conv in conversations
    ]


@router.patch("/{conversation_id}/title", status_code=status.HTTP_200_OK)
async def rename_conversation(
    conversation_id: str,
    body: ConversationTitleIn,
    request: Request,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Manually rename a conversation.

    A manual title is never overwritten by automatic title generation
    (title_source becomes 'manual'). Emits a ``conversation_renamed``
    audit event.
    """
    correlation_id = getattr(request.state, "correlation_id", None)
    user_id = str(current_user.id)

    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    conv = result.scalar_one_or_none()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="conversation not found",
        )

    new_title = (body.title or "").strip() or None
    conv.title = new_title
    conv.title_source = "manual"

    db.add(
        AuditEvent(
            event_name="conversation_renamed",
            user_id=user_id,
            conversation_id=conversation_id,
            correlation_id=correlation_id or "",
            status="succeeded",
            event_metadata={"title": new_title},
        )
    )
    await db.commit()

    return {
        "id": str(conv.id),
        "title": conv.title,
        "title_source": conv.title_source,
    }


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str,
    request: Request,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Hard-delete a conversation owned by the current user.

    Returns ``204`` on success. Returns ``404`` if the conversation does not exist
    or belongs to another user (never ``403`` with details, to avoid user enumeration).

    Deletes the conversation, all its messages, parts, documents, tool calls,
    compaction snapshots, and revokes any share links. Emits a ``conversation_deleted``
    audit event with actor, conversation_id, message_count, share_links_revoked,
    correlation_id. Credit ledger entries are RETAINED (financial/audit records
    outlive the conversation; the audit event references them).
    """
    correlation_id = getattr(request.state, "correlation_id", None)
    user_id = str(current_user.id)

    # Find the conversation owned by the current user
    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    conv = result.scalar_one_or_none()

    if conv is None:
        # 404 for non-existent or other user's conversation (never 403 with details)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="conversation not found",
        )

    # Count messages and share links in a single query for audit
    from sqlalchemy import tuple_
    counts_result = await db.execute(
        select(
            func.count(Message.id).label("message_count"),
            func.count(Share.id).label("share_links_revoked"),
        ).where(
            tuple_(Message.conversation_id, Share.conversation_id) == (conversation_id, conversation_id)
        )
    )
    counts = counts_result.one()
    message_count = counts.message_count
    share_links_revoked = counts.share_links_revoked

    # Hard delete the conversation (cascades to messages, parts, documents,
    # tool_calls, compaction_snapshots, shares via ondelete="CASCADE")
    await db.delete(conv)

    # Audit event
    db.add(
        AuditEvent(
            event_name="conversation_deleted",
            user_id=user_id,
            conversation_id=conversation_id,
            correlation_id=correlation_id or "",
            status="succeeded",
            event_metadata={
                "message_count": message_count,
                "share_links_revoked": share_links_revoked,
            },
        )
    )

    await db.commit()

    return None


async def _owned_conversation_or_404(
    db: AsyncSession, conversation_id: str, user_id: str
) -> None:
    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="conversation not found",
        )


@router.get("/{conversation_id}/audit", response_model=List[AuditEventOut])
async def get_conversation_audit(
    conversation_id: str,
    correlation_id: str | None = None,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Return the audit trail of one conversation owned by the current user.

    Read-only: emits no audit event of its own. A conversation owned by
    someone else is indistinguishable from a missing one (404), matching
    the rename/delete routes. ``correlation_id`` filters to one turn's
    linked events (issue #14 verification path).
    """
    user_id = str(current_user.id)
    await _owned_conversation_or_404(db, conversation_id, user_id)

    query = select(AuditEvent).where(
        AuditEvent.conversation_id == conversation_id
    )
    if correlation_id:
        query = query.where(AuditEvent.correlation_id == correlation_id)
    events = await db.execute(query.order_by(AuditEvent.created_at))
    return [
        AuditEventOut(
            id=str(e.id),
            event_name=e.event_name,
            status=e.status,
            tool_name=e.tool_name,
            model=e.model,
            tokens_used=e.tokens_used,
            cost_cents=e.cost_cents,
            latency_ms=e.latency_ms,
            error_message=e.error_message,
            error_code=e.error_code if isinstance(e.error_code, str) else None,
            event_metadata=e.event_metadata,
            correlation_id=e.correlation_id,
            created_at=e.created_at,
        )
        for e in events.scalars().all()
    ]


@router.get("/{conversation_id}/audit/reconstruction")
async def get_conversation_audit_reconstruction(
    conversation_id: str,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Reconstruct the conversation flow from audit events alone (#14).

    Returns the ordered steps, per-correlation completeness checks
    (message/tool/compaction/credit lifecycles), taxonomy coverage,
    token/cost totals and sanitized sources — no message content.
    """
    user_id = str(current_user.id)
    await _owned_conversation_or_404(db, conversation_id, user_id)

    events = await db.execute(
        select(AuditEvent)
        .where(AuditEvent.conversation_id == conversation_id)
        .order_by(AuditEvent.created_at)
    )
    return {
        "conversation_id": conversation_id,
        **reconstruct_flow(events.scalars().all()),
    }


class ResponseReviewIn(BaseModel):
    """One labeled review of a completed response (issue #150).

    The reviewer names the response by ``turn_key`` or assistant
    ``message_id`` (both are in the completion audit metadata),
    the fact ids that should have been retrieved, and whether the
    answer was correct. The classification itself is derived from
    the logged retrieval facts, never from the request body.
    """

    turn_key: str | None = None
    message_id: str | None = None
    expected_fact_ids: List[str] = []
    answer_correct: bool


async def _conversation_events(
    db: AsyncSession, conversation_id: str
) -> list[AuditEvent]:
    events = await db.execute(
        select(AuditEvent)
        .where(AuditEvent.conversation_id == conversation_id)
        .order_by(AuditEvent.created_at)
    )
    return list(events.scalars().all())


def _retrieval_eval_aggregate(events: list[AuditEvent]) -> dict:
    logged = sum(
        1
        for event in events
        if event.event_name == "message_completed"
        and isinstance(
            (event.event_metadata or {}).get("retrieval_log"), dict
        )
    )
    return aggregate_review_metadata(
        (
            event.event_metadata
            for event in events
            if event.event_name == "response_classified"
        ),
        logged_responses=logged,
    )


@router.post("/{conversation_id}/audit/reviews")
async def review_conversation_response(
    conversation_id: str,
    body: ResponseReviewIn,
    request: Request,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Classify one response retrieval vs generation (issue #150).

    Reads the retrieved facts from the response's own
    ``message_completed`` audit event, derives the classification,
    appends a ``response_classified`` audit event (re-reviewing
    the same response supersedes it in the aggregate), and
    returns the classification plus the conversation aggregate.
    Owner-only, like the rest of the audit surface.
    """
    user_id = str(current_user.id)
    await _owned_conversation_or_404(db, conversation_id, user_id)
    if not body.turn_key and not body.message_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="turn_key or message_id is required",
        )

    events = await _conversation_events(db, conversation_id)
    completion = None
    for event in events:
        if event.event_name != "message_completed":
            continue
        meta = event.event_metadata or {}
        if body.turn_key and meta.get("turn_key") == body.turn_key:
            completion = event
        elif body.message_id and meta.get("message_id") == body.message_id:
            completion = event
    if completion is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="completed response not found",
        )

    meta = completion.event_metadata or {}
    result = classify_from_metadata(
        meta,
        expected_fact_ids=body.expected_fact_ids,
        answer_correct=body.answer_correct,
    )
    db.add(
        AuditEvent(
            event_name="response_classified",
            user_id=user_id,
            conversation_id=conversation_id,
            correlation_id=completion.correlation_id,
            status="succeeded",
            event_metadata={
                **result,
                "completion_status": completion.status,
                "turn_key": meta.get("turn_key"),
                "message_id": meta.get("message_id"),
                "retrieval_log_status": (
                    (meta.get("retrieval_log") or {}).get("status")
                    if isinstance(meta.get("retrieval_log"), dict)
                    else None
                ),
            },
        )
    )
    await db.commit()

    events = await _conversation_events(db, conversation_id)
    return {
        "conversation_id": conversation_id,
        "turn_key": meta.get("turn_key"),
        "message_id": meta.get("message_id"),
        **result,
        "aggregate": _retrieval_eval_aggregate(events),
    }


@router.get("/{conversation_id}/audit/retrieval-eval")
async def get_conversation_retrieval_eval(
    conversation_id: str,
    current_user = Depends(get_current_manager),
    db: AsyncSession = Depends(get_db),
):
    """Aggregate retrieval vs generation counts (issue #150).

    ``logged_responses`` counts completions carrying a retrieval
    log; the classification counts cover reviewed responses
    (latest review per response), with the dominant failure layer
    named so it is visible before ranking or prompt changes.
    """
    user_id = str(current_user.id)
    await _owned_conversation_or_404(db, conversation_id, user_id)
    events = await _conversation_events(db, conversation_id)
    return {
        "conversation_id": conversation_id,
        **_retrieval_eval_aggregate(events),
    }
