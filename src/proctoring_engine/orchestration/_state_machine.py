"""Session lifecycle state machine.

The transition table is documented in :mod:`docs/07-api-orchestration-design.md`
§2 and :mod:`docs/proctoring-engine-v1-spec.md` §"Termination policy".
The rules:

- ``pending`` → ``active`` happens on the first successful WebSocket
  handshake (already implemented in the WebSocket layer — this module
  does **not** drive that transition; the WebSocket handler does the
  PENDING→ACTIVE move directly to avoid a circular dependency).
- ``active`` → ``terminated`` is the only transition the fusion
  engine can trigger automatically; it's also the path admins use
  to end a session manually.
- ``terminated`` → ``under_review`` is allowed (auto-terminations
  should be reviewed, not just disputed ones).
- ``under_review`` is **terminal from the engine's perspective** —
  every other transition out is rejected.
- All other transitions not listed in :data:`_ALLOWED` are rejected
  at the state-machine layer and tested as such.

This module is the **single source of truth** for transitions on
``ExamSession.status`` that didn't already happen in the WebSocket
handshake (PENDING→ACTIVE).  Keeping the rules here means a future
move of the WebSocket handler can't silently widen the transition
table.
"""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Final
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from proctoring_engine.metrics import record_session_transition
from sqlalchemy.orm.attributes import set_committed_value

from proctoring_engine.models import (
    ExamSession,
    LmsDeliveryOutbox,
    LmsDeliveryStatus,
    SessionStatus,
)


#: Target statuses that enqueue a transactional LMS callback outbox row.
_LMS_NOTIFY_STATUSES: Final[frozenset[SessionStatus]] = frozenset(
    {SessionStatus.TERMINATED, SessionStatus.COMPLETED}
)


#: Closed transition table.  Keys are the *current* status; values are
#: the set of statuses the engine may move that session to.  Adding a
#: row here is a schema- and audit-meaningful change that must be
#: reflected in :mod:`docs/07-api-orchestration-design.md` §2 and the
#: integration test suite.
_ALLOWED: Final[dict[SessionStatus, frozenset[SessionStatus]]] = {
    SessionStatus.PENDING: frozenset(
        {SessionStatus.ACTIVE, SessionStatus.TERMINATED}
    ),
    # ``ACTIVE → UNDER_REVIEW`` is deliberately disallowed: an upheld
    # review on a non-terminating flag mid-exam must not lock out a
    # reconnecting student or disable automatic termination (since
    # UNDER_REVIEW is terminal from the engine's perspective).
    SessionStatus.ACTIVE: frozenset(
        {
            SessionStatus.COMPLETED,
            SessionStatus.TERMINATED,
        }
    ),
    SessionStatus.COMPLETED: frozenset({SessionStatus.UNDER_REVIEW}),
    # TERMINATED → REINSTATED is the fast-track-undo path for the
    # accumulated-score termination (``05-fusion-flagging-engine-design.md``
    # §Path 3): when ``medium_score_action=auto_terminate`` fires, a
    # live proctor can immediately reinstate via the existing
    # ``ProctorReview`` overturn path rather than waiting for a full
    # review cycle.  This is the one new transition added in turn N+12
    # (item 4); ``REINSTATED → UNDER_REVIEW`` is also allowed so the
    # same session can still be put under review if the overturn was
    # wrong.
    SessionStatus.TERMINATED: frozenset(
        {SessionStatus.UNDER_REVIEW, SessionStatus.REINSTATED}
    ),
    # ``REINSTATED → TERMINATED`` enables append-only re-termination if
    # another termination-triggering violation occurs after reinstatement
    # (see Step 4, Part B-3).
    SessionStatus.REINSTATED: frozenset(
        {SessionStatus.UNDER_REVIEW, SessionStatus.TERMINATED}
    ),
    # UNDER_REVIEW is terminal from the engine's perspective.
    SessionStatus.UNDER_REVIEW: frozenset(),
}


class InvalidSessionTransition(Exception):
    """Raised when a state transition is not in :data:`_ALLOWED`.

    The route handler maps this to HTTP 409 with the closed error
    code ``invalid_session_transition`` (see
    :mod:`proctoring_engine.orchestration._routes`).
    """

    def __init__(self, current: SessionStatus, target: SessionStatus) -> None:
        super().__init__(
            f"transition {current.value!r} -> {target.value!r} is not allowed"
        )
        self.current = current
        self.target = target


def can_transition(
    current: SessionStatus, target: SessionStatus
) -> bool:
    """Return ``True`` iff ``current → target`` is an allowed transition.

    Pure function over the ``SessionStatus`` enum; consults the
    :data:`_ALLOWED` table.  No side effects; safe to call from
    composition paths where the actual move is conditional.
    """

    return target in _ALLOWED.get(current, frozenset())


def assert_transition(
    current: SessionStatus, target: SessionStatus
) -> None:
    """Raise :class:`InvalidSessionTransition` if the move is not allowed.

    Use this when the caller has already decided the move is going to
    happen and needs a fail-closed guard against a stale status read.
    """

    if not can_transition(current, target):
        raise InvalidSessionTransition(current, target)


def _default_lms_max_attempts() -> int:
    from os import getenv

    raw = getenv("LMS_DELIVERY_MAX_ATTEMPTS", "")
    if not raw.strip():
        return 5
    try:
        parsed = int(raw)
    except ValueError:
        return 5
    return parsed if parsed >= 1 else 5


def apply_transition(
    exam_session: ExamSession,
    target: SessionStatus,
    *,
    db: Session,
    commit: bool = True,
    lms_max_attempts: int | None = None,
) -> None:
    """Lock ``exam_session`` row, validate transition, update status, and optionally commit.

    Issues ``SELECT status FROM exam_sessions WHERE id = :id FOR UPDATE``
    inside ``db.no_autoflush`` so concurrent transitions serialize on
    PostgreSQL and ``assert_transition`` always inspects the fresh,
    locked database status rather than a potentially stale ORM attribute.

    On SQLite, ``FOR UPDATE`` is ignored by the engine, so concurrency
    safety must be verified against PostgreSQL; the fresh scalar read
    still protects against stale cached ORM state in SQLite tests.

    Pass ``commit=False`` when the caller needs to include additional
    writes (e.g. ``TerminationRecord`` or ``ProctorReview``) in the same
    transaction before calling ``db.commit()``.
    """

    t0 = time.perf_counter()
    succeeded = False
    try:
        with db.no_autoflush:
            locked_status = db.execute(
                select(ExamSession.status)
                .where(ExamSession.id == exam_session.id)
                .with_for_update()
            ).scalar_one()
        assert_transition(locked_status, target)
        # Sync committed_state to the locked DB value before assigning target so
        # SQLAlchemy always emits the UPDATE even when the stale in-memory ORM
        # attribute already happened to equal ``target``.
        set_committed_value(exam_session, "status", locked_status)
        exam_session.status = target

        # Transactional outbox: stage a PENDING LMS delivery record inside the
        # same SELECT ... FOR UPDATE transaction so a crash after commit never
        # drops a TERMINATED/COMPLETED notification (and a rollback drops both).
        if target in _LMS_NOTIFY_STATUSES:
            transition_id = uuid.uuid4()
            now_utc = datetime.now(timezone.utc)
            db.add(
                LmsDeliveryOutbox(
                    id=transition_id,
                    exam_session_id=exam_session.id,
                    target_status=target.value,
                    idempotency_key=f"{exam_session.id}:{transition_id}",
                    status=LmsDeliveryStatus.PENDING,
                    attempt_count=0,
                    max_attempts=(
                        lms_max_attempts
                        if lms_max_attempts is not None and lms_max_attempts >= 1
                        else _default_lms_max_attempts()
                    ),
                    next_attempt_at=now_utc,
                    payload={
                        "transition_id": str(transition_id),
                        "exam_session_id": str(exam_session.id),
                        "participant_id": str(exam_session.participant_id),
                        "lti_issuer": exam_session.lti_issuer,
                        "lti_context_id": exam_session.lti_context_id,
                        "exam_reference": exam_session.exam_reference,
                        "attempt_reference": exam_session.attempt_reference,
                        "target_status": target.value,
                        "accumulated_medium_score": float(
                            exam_session.accumulated_medium_score or 0.0
                        ),
                        "occurred_at": now_utc.isoformat(),
                    },
                )
            )

        if commit:
            db.commit()
        succeeded = True
    finally:
        record_session_transition(
            target.value,
            time.perf_counter() - t0,
            succeeded=succeeded,
        )


def allowed_targets(current: SessionStatus) -> frozenset[SessionStatus]:
    """Return the set of statuses reachable from ``current``.

    Useful for tests, admin tooling, and observability hooks that
    want to inspect the state machine without mutating anything.
    """

    return _ALLOWED.get(current, frozenset())


__all__ = [
    "InvalidSessionTransition",
    "allowed_targets",
    "apply_transition",
    "assert_transition",
    "can_transition",
]
