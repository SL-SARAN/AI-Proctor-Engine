"""FastAPI WebSocket endpoint for the exam proctoring protocol.

Implements the authenticated WebSocket connection described in
``docs/02-ingestion-layer-design.md`` §2.  One connection per exam
session, authenticated by the HS256 session token issued during the
LTI 1.3 launch.

**Connection lifecycle:**

1. Client opens ``ws://<host>/ws`` carrying the session token in the
   ``Sec-WebSocket-Protocol`` subprotocol header.  The header takes
   the form ``proctoring-v1.<jwt>`` — the leading ``proctoring-v1.``
   prefix is a fixed protocol discriminator that scopes the token to
   this engine and stops an arbitrary ``Authorization``-shaped string
   being misinterpreted as a token on a different service.  The token
   is **never** accepted via a query parameter: a query parameter
   lands in reverse-proxy and load-balancer access logs the same way
   the LTI redirect's token did, and the same fix applies at this
   layer (RFC 6455 ``Sec-WebSocket-Protocol``).
2. Server validates the token, verifies the session exists and is in
   an acceptable status (``PENDING``, ``ACTIVE``, or ``REINSTATED``),
   transitions ``PENDING → ACTIVE``, sends ``session_ready``, and
   starts the heartbeat ticker.
3. Each client message is parsed via :func:`parse_client_message`,
   pushed into the :class:`TelemetryEventBuffer`, and acked with a
   monotonic sequence number.
4. On a kill-switch decision, the server sends a
   :class:`KillSwitchDeliver` and waits for the client's
   :class:`KillSwitchAcknowledge`.
5. On disconnect (clean or unclean), the heartbeat ticker stops and
   resources are released.

**Heartbeat:**

A server-initiated application-level ping every
``heartbeat_interval_seconds`` (default 5 s).  Client ``{"type": "pong"}``
messages update ``last_pong_at`` and renew the session connection lease.
If no pong is received within ``heartbeat_timeout_seconds`` (default
15 s), the connection is closed with :data:`WS_CLOSE_HEARTBEAT_TIMEOUT`
(``4007``).  (The original design doc's ``connection_lost`` MEDIUM flag
is not implemented.)

**Reconnect:**

A client may reconnect with the same session token to the same
``ExamSession`` row as long as the session hasn't reached a terminal
status (``COMPLETED``, ``TERMINATED``, ``UNDER_REVIEW``).  A
``REINSTATED`` session is connectable and remains ``REINSTATED``.  The
handler verifies this at connection time and rejects stale tokens.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid as _uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from proctoring_engine.fusion.policy_store import PolicyConfigCache
    from proctoring_engine.fusion.state_store import AggregatorStateStore

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from proctoring_engine.metrics import WS_ACTIVE_CONNECTIONS, record_ws_close
from proctoring_engine.lti.session_token import (
    SessionClaims,
    SessionTokenError,
    SessionTokenExpired,
    SessionTokenInvalid,
    decode_session_token,
)
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.models import DeliveryStatus, ExamSession, SessionStatus
from proctoring_engine.websocket.client import (
    ClientMessageType,
    EnvelopeValidationError,
    KillSwitchAcknowledge,
    parse_client_message,
)
from proctoring_engine.websocket.lease import (
    ConnectionLeaseStore,
    InMemoryConnectionLeaseStore,
)
from proctoring_engine.websocket.server import (
    DeliveryService,
    SessionReadyDeliver,
    SessionReadyPayload,
    TelemetryEventBuffer,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Close codes (per RFC 6455 §7.4.2, application-defined range 4000–4999)
# ---------------------------------------------------------------------------

WS_CLOSE_AUTH_FAILED = 4001
"""Token is invalid or missing."""

WS_CLOSE_AUTH_EXPIRED = 4002
"""Token signature is valid but expired."""

WS_CLOSE_SESSION_INVALID = 4003
"""Session does not exist or is in a terminal state."""

WS_CLOSE_SESSION_MISMATCH = 4004
"""The ``session_id`` in a message doesn't match the token's session."""

WS_CLOSE_NOT_LEARNER = 4005
"""Only learners may open a telemetry WebSocket."""

WS_CLOSE_PROTOCOL_ERROR = 4006
"""The client sent a message that could not be parsed."""

WS_CLOSE_HEARTBEAT_TIMEOUT = 4007
"""No pong received within the grace window."""

WS_CLOSE_IDENTITY_BACKEND_UNAVAILABLE = 4008
"""Identity backend could not be constructed and no valid override exists."""

WS_CLOSE_CONSENT_REQUIRED = 4009
"""Consent has not been recorded for this session."""

WS_CLOSE_SESSION_ALREADY_CONNECTED = 4010
"""Another active WebSocket already holds the lease for this session."""


# ---------------------------------------------------------------------------
# Router dependencies (test-injectable)
# ---------------------------------------------------------------------------

@dataclass
class _WsRouterDeps:
    """Injected dependencies for the WebSocket router.

    Mirrors ``_RouterDeps`` from the LTI layer — the same
    pattern of explicit, test-injectable wiring.
    """

    settings: LtiSettings
    get_db: Callable[[], Session]
    event_buffer: TelemetryEventBuffer
    heartbeat_interval_seconds: float = 5.0
    heartbeat_timeout_seconds: float = 15.0
    kill_switch_close_grace_seconds: float = 5.0
    lease_store: ConnectionLeaseStore | None = None
    agg_state_store: AggregatorStateStore | None = None
    policy_cache: PolicyConfigCache | None = None
    policy_snapshot_factory: Callable[[], Any] | None = None
    exemptions_factory: Callable[[_uuid.UUID], Any] | None = None


# ---------------------------------------------------------------------------
# Session lookup helper
# ---------------------------------------------------------------------------

_CONNECTABLE_STATUSES = frozenset(
    {SessionStatus.PENDING, SessionStatus.ACTIVE, SessionStatus.REINSTATED}
)


def _lookup_session(
    db: Session,
    session_id: str,
) -> ExamSession | None:
    """Return the ``ExamSession`` if it exists and is connectable,
    otherwise ``None``.
    """

    try:
        sid = _uuid.UUID(session_id)
    except (ValueError, AttributeError):
        return None

    return (
        db.query(ExamSession)
        .filter(
            ExamSession.id == sid,
            ExamSession.status.in_(
                [s.value for s in _CONNECTABLE_STATUSES]
            ),
        )
        .first()
    )


def _activate_session(db: Session, exam_session: ExamSession) -> tuple[bool, str | None]:
    """Transition a PENDING session to ACTIVE on first WebSocket connect.

    Locks the owning ``Participant`` row ``FOR UPDATE`` first (matching
    ``process_launch`` lock order to avoid deadlocks) and verifies that no
    *other* session for the same participant is already ``ACTIVE`` or
    ``REINSTATED``.  This closes the two-PENDING-sessions bypass where a
    student pre-launches two exams before connecting to either WebSocket.

    Returns ``(ok, error_kind)`` where ``error_kind`` is:
    * ``None`` when the session is connectable and ready.
    * ``"other_active"`` when another session for this participant is
      already ``ACTIVE`` or ``REINSTATED``.
    * ``"invalid"`` when the session moved to a non-connectable status.
    """
    from sqlalchemy import select as _select
    from proctoring_engine.models import Participant as _Participant
    from proctoring_engine.orchestration._state_machine import (
        InvalidSessionTransition,
        apply_transition,
    )

    if exam_session.status == SessionStatus.PENDING:
        # Lock Participant first (same order as process_launch) so
        # concurrent launches and activations serialize cleanly.
        with db.no_autoflush:
            db.execute(
                _select(_Participant.id)
                .where(_Participant.id == exam_session.participant_id)
                .with_for_update()
            ).scalar_one_or_none()
            other_active = db.execute(
                _select(ExamSession.id)
                .where(
                    ExamSession.participant_id == exam_session.participant_id,
                    ExamSession.id != exam_session.id,
                    ExamSession.status.in_(
                        [SessionStatus.ACTIVE, SessionStatus.REINSTATED]
                    ),
                )
                .limit(1)
            ).scalar_one_or_none()
        if other_active is not None:
            db.rollback()
            return False, "other_active"
        try:
            apply_transition(exam_session, SessionStatus.ACTIVE, db=db)
        except InvalidSessionTransition:
            # A concurrent request already moved the session out of PENDING
            # (e.g. another handshake activated it or an admin terminated it).
            db.rollback()
            db.refresh(exam_session)
            if exam_session.status in _CONNECTABLE_STATUSES:
                return True, None
            return False, "invalid"
    if exam_session.status in _CONNECTABLE_STATUSES:
        return True, None
    return False, "invalid"


# ---------------------------------------------------------------------------
# Subprotocol token extraction
# ---------------------------------------------------------------------------

# The fixed marker and prefix that scope the subprotocol to this engine.
# Clients offer both ``proctoring-v1`` and ``proctoring-v1.<jwt>`` so the
# server can select the bare marker without echoing the session token
# back in the 101 Switching Protocols response header.
_SUBPROTOCOL_MARKER = "proctoring-v1"
_SUBPROTOCOL_PREFIX = "proctoring-v1."


def _extract_token_from_subprotocol(websocket: WebSocket) -> str | None:
    """Pull the JWT out of the ``Sec-WebSocket-Protocol`` header.

    Returns the JWT string if exactly one offered subprotocol has the
    :data:`_SUBPROTOCOL_PREFIX` prefix, ``None`` otherwise.  Per RFC
    6455 §4.1, the client may offer multiple subprotocols in a
    comma-separated list; we accept the first one that matches our
    prefix.  A header that is missing entirely, carries only
    non-matching values, or carries multiple matching values is
    treated as malformed.
    """

    # Starlette / FastAPI exposes the parsed header values as a
    # comma-separated list of strings (the wire format from RFC
    # 6455 §1.9).  ``websocket.headers.get("sec-websocket-protocol")``
    # returns the raw string, which is the shape we want to split.
    raw = websocket.headers.get("sec-websocket-protocol")
    if not raw:
        return None

    offered = [segment.strip() for segment in raw.split(",") if segment.strip()]
    matching = [
        value for value in offered if value.startswith(_SUBPROTOCOL_PREFIX)
    ]
    if len(matching) != 1:
        return None

    return matching[0][len(_SUBPROTOCOL_PREFIX):]


def _echo_subprotocol(websocket: WebSocket) -> str | None:
    """Return the subprotocol value to echo on ``accept()``.

    Per RFC 6455 §4.2.2, browsers require the server to select one of
    the offered subprotocols.  When the client offers the bare
    ``proctoring-v1`` marker alongside ``proctoring-v1.<jwt>``, we
    select only the bare marker so the session token is never echoed
    back in the HTTP 101 response headers.
    """

    raw = websocket.headers.get("sec-websocket-protocol")
    if not raw:
        return None
    offered = [segment.strip() for segment in raw.split(",") if segment.strip()]
    if _SUBPROTOCOL_MARKER in offered:
        return _SUBPROTOCOL_MARKER
    return None


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------

def build_ws_router(deps: _WsRouterDeps) -> APIRouter:
    """Build the WebSocket router for the telemetry connection.

    The factory pattern matches the LTI layer so the test suite can
    inject its own dependencies without monkey-patching.
    """

    router = APIRouter(tags=["websocket"])
    ttl_seconds = (
        deps.heartbeat_timeout_seconds + deps.heartbeat_interval_seconds + 5.0
    )
    lease_store: ConnectionLeaseStore = (
        deps.lease_store
        if deps.lease_store is not None
        else InMemoryConnectionLeaseStore(
            ttl_seconds=max(1, math.ceil(ttl_seconds))
        )
    )
    from proctoring_engine.fusion.state_store import (
        InMemoryAggregatorStateStore,
    )

    agg_state_store: AggregatorStateStore = (
        deps.agg_state_store
        if deps.agg_state_store is not None
        else InMemoryAggregatorStateStore()
    )

    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        # ------------------------------------------------------------------
        # 1. Extract and validate the session token
        #
        # The token arrives in the ``Sec-WebSocket-Protocol`` subprotocol
        # header, never as a query parameter.  The header value is
        # ``proctoring-v1.<jwt>`` — the ``proctoring-v1.`` prefix is a
        # fixed protocol discriminator that scopes the token to this
        # engine; without it, an arbitrary token-shaped string from a
        # different service could be misinterpreted as ours.
        #
        # A query-parameter fallback is deliberately **not** supported.
        # A query parameter on the wss:// URL lands in reverse-proxy and
        # load-balancer access logs the same way the LTI redirect's
        # ``?session_token=...`` did, and the fix at that layer (URL
        # fragment) does not apply here — fragments are never sent to
        # the server, so the server cannot authenticate against them.
        # The Sec-WebSocket-Protocol header is the RFC 6455 mechanism
        # ------------------------------------------------------------------
        # 1. Accept the WebSocket handshake upon entry
        #
        # Accept the WebSocket handshake immediately so that any subsequent
        # authentication, authorization, or session validation rejection
        # transmits a real RFC 6455 application close frame (with explicit code
        # e.g. 4001, 4005, 4009, 4003 and human-readable reason string) over the
        # wire, rather than aborting at the HTTP layer with HTTP 403 (which
        # obscures the cause and manifests as code 1006 abnormal closure).
        # ------------------------------------------------------------------
        await websocket.accept(subprotocol=_echo_subprotocol(websocket))

        # ------------------------------------------------------------------
        # 2. Extract and validate the session token
        #
        # The token arrives in the ``Sec-WebSocket-Protocol`` subprotocol
        # header, never as a query parameter.
        # ------------------------------------------------------------------
        token = _extract_token_from_subprotocol(websocket)
        if token is None:
            await _close_ws(websocket, 
                code=WS_CLOSE_AUTH_FAILED,
                reason="Missing or malformed Sec-WebSocket-Protocol token.",
            )
            return

        try:
            claims: SessionClaims = decode_session_token(
                token, settings=deps.settings
            )
        except SessionTokenExpired:
            await _close_ws(websocket, 
                code=WS_CLOSE_AUTH_EXPIRED, reason="Token expired."
            )
            return
        except SessionTokenInvalid:
            await _close_ws(websocket, 
                code=WS_CLOSE_AUTH_FAILED, reason="Invalid token."
            )
            return

        # Only learner-role tokens may open a telemetry connection.
        if claims.role != AppRole.LEARNER:
            await _close_ws(websocket, 
                code=WS_CLOSE_NOT_LEARNER,
                reason="Only learner-role tokens may open a telemetry connection.",
            )
            return

        # ------------------------------------------------------------------
        # 3. Pre-check session exists and consent is recorded, then release
        #    the DB connection BEFORE awaiting the Redis/lease network call
        #    so no pooled connection sits idle-in-transaction during I/O.
        # ------------------------------------------------------------------
        db = deps.get_db()
        try:
            exam_session = _lookup_session(db, claims.session_id)
            if exam_session is None:
                close_code = WS_CLOSE_SESSION_INVALID
                close_reason = "Session not found or in terminal state."
            elif exam_session.consent_recorded_at is None:
                close_code = WS_CLOSE_CONSENT_REQUIRED
                close_reason = "Consent has not been recorded for this session."
            else:
                close_code = None
                close_reason = ""
                early_policy_config_id = exam_session.policy_config_id
                early_participant_id = exam_session.participant_id
                early_exam_reference = exam_session.exam_reference
        finally:
            db.close()

        if close_code is not None:
            await _close_ws(websocket, code=close_code, reason=close_reason)
            return

        # Resolve PolicySnapshot with NO DB connection held (prevents pool
        # self-deadlock under concurrent exam-start spikes) and BEFORE
        # acquiring the lease or transitioning PENDING -> ACTIVE.
        from proctoring_engine.config import get_settings

        use_hardcoded_policy = get_settings().use_hardcoded_policy
        if deps.policy_snapshot_factory is not None:
            policy_snapshot = deps.policy_snapshot_factory()
        else:
            from proctoring_engine.fusion.policy_store import (
                load_policy_snapshot_for_session,
            )

            try:
                policy_snapshot = await asyncio.to_thread(
                    load_policy_snapshot_for_session,
                    deps.get_db,
                    early_policy_config_id,
                    cache=deps.policy_cache,
                    use_hardcoded=use_hardcoded_policy,
                )
            except LookupError as exc:
                logger.error(
                    "Failed to load PolicyConfig %s for session %s: %s",
                    early_policy_config_id,
                    claims.session_id,
                    exc,
                )
                await _close_ws(websocket, 
                    code=WS_CLOSE_SESSION_INVALID,
                    reason="Policy configuration not found for session.",
                )
                return

        # Layer 1: acquire single-connection session lease before opening
        # the activation transaction, mutating DB state, or starting threads.
        conn_id = str(_uuid.uuid4())
        acquired = await lease_store.acquire(claims.session_id, conn_id)
        if not acquired:
            logger.warning(
                "Rejecting duplicate WebSocket connection for session %s.",
                claims.session_id,
            )
            await _close_ws(websocket, 
                code=WS_CLOSE_SESSION_ALREADY_CONNECTED,
                reason="Session already has an active WebSocket connection.",
            )
            return

        lease_held = True
        try:
            db = deps.get_db()
            identity_backend_unavailable = False  # Signal to dispatcher
            try:
                exam_session = _lookup_session(db, claims.session_id)
                if exam_session is None:
                    await _close_ws(websocket, 
                        code=WS_CLOSE_SESSION_INVALID,
                        reason="Session not found or in terminal state.",
                    )
                    return

                if exam_session.consent_recorded_at is None:
                    await _close_ws(websocket, 
                        code=WS_CLOSE_CONSENT_REQUIRED,
                        reason="Consent has not been recorded for this session.",
                    )
                    return

                # ----------------------------------------------------------
                # 4. Attempt identity backend construction after validation
                # ----------------------------------------------------------
                from proctoring_engine.inference.identity_match import (
                    FaceRecognitionBackend,
                )
                from proctoring_engine.models import (
                    IdentityVerificationStatus,
                    IdentityVerificationOverrideRequest,
                    OverrideRequestStatus,
                )
                from sqlalchemy import select

                identity_backend_available = False
                valid_override_exists = False

                try:
                    # Attempt to construct the identity backend
                    FaceRecognitionBackend()
                    identity_backend_available = True
                except ImportError:
                    # face_recognition library not available
                    identity_backend_available = False
                    # Check for valid approved override
                    stmt = select(IdentityVerificationOverrideRequest).where(
                        IdentityVerificationOverrideRequest.exam_session_id == exam_session.id,
                        IdentityVerificationOverrideRequest.status == OverrideRequestStatus.APPROVED,
                        IdentityVerificationOverrideRequest.valid_from <= func.now(),
                        IdentityVerificationOverrideRequest.valid_until >= func.now(),
                    )
                    override_result = db.execute(stmt).scalar_one_or_none()
                    valid_override_exists = override_result is not None

                # Handle the three cases based on identity backend availability and override status
                if identity_backend_available:
                    # Case 1: Backend available - proceed normally
                    activated, err_kind = _activate_session(db, exam_session)
                    if not activated:
                        if err_kind == "other_active":
                            await _close_ws(websocket, 
                                code=WS_CLOSE_SESSION_ALREADY_CONNECTED,
                                reason="Participant already has another active exam session.",
                            )
                        else:
                            await _close_ws(websocket, 
                                code=WS_CLOSE_SESSION_INVALID,
                                reason="Session not found or in terminal state.",
                            )
                        return
                    # Note: identity_verification_status will be set to PENDING_CHECK by default
                    # and updated to VERIFIED/FAILED_TO_MATCH by the aggregator later
                elif valid_override_exists:
                    # Case 2: Backend unavailable but valid override exists.
                    # Activate FIRST so a concurrent PENDING -> ACTIVE rollback
                    # cannot wipe identity_verification_status, then persist
                    # UNAVAILABLE unconditionally (covers ACTIVE/REINSTATED too).
                    activated, err_kind = _activate_session(db, exam_session)
                    if not activated:
                        if err_kind == "other_active":
                            await _close_ws(websocket, 
                                code=WS_CLOSE_SESSION_ALREADY_CONNECTED,
                                reason="Participant already has another active exam session.",
                            )
                        else:
                            await _close_ws(websocket, 
                                code=WS_CLOSE_SESSION_INVALID,
                                reason="Session not found or in terminal state.",
                            )
                        return
                    exam_session.identity_verification_status = (
                        IdentityVerificationStatus.UNAVAILABLE
                    )
                    db.commit()
                    # Signal to the dispatcher that identity backend is unavailable
                    # so it emits the mandatory-review flag
                    identity_backend_unavailable = True
                else:
                    # Case 3: Backend unavailable and no valid override
                    # Transition session to TERMINATED atomically under row lock.
                    from proctoring_engine.models import TerminationRecord
                    from proctoring_engine.orchestration._state_machine import (
                        InvalidSessionTransition,
                        apply_transition,
                    )

                    try:
                        apply_transition(
                            exam_session,
                            SessionStatus.TERMINATED,
                            db=db,
                            commit=False,
                        )
                    except InvalidSessionTransition:
                        # A concurrent handshake or admin action already moved
                        # the session to a terminal state; still close 4008.
                        db.rollback()
                    else:
                        termination_record = TerminationRecord(
                            exam_session_id=exam_session.id,
                            triggering_flag_id=None,  # No flag triggered this termination
                            reason="identity_backend_unavailable_no_override",
                            client_delivery_status=DeliveryStatus.SENT,  # We're about to send the close
                            lms_delivery_status=DeliveryStatus.SENT,
                        )
                        db.add(termination_record)
                        db.commit()

                    # Structured observability log line at WARNING level.
                    logger.warning(
                        "termination.session_blocked session_id=%s reason=%s "
                        "detail=%s",
                        str(exam_session.id),
                        "identity_backend_unavailable_no_override",
                        "identity backend could not be constructed and no "
                        "IdentityVerificationOverrideRequest covers this session",
                    )

                    # Close WebSocket with specific close code
                    await _close_ws(websocket, 
                        code=WS_CLOSE_IDENTITY_BACKEND_UNAVAILABLE,
                        reason="Identity backend unavailable and no valid override exists.",
                    )
                    return

                # Copy scalar fields before closing the handshake DB session so we
                # don't hold a pooled connection open for the entire exam or hit
                # DetachedInstanceError later.
                session_id_uuid = exam_session.id
                session_status_value = exam_session.status.value
                participant_id = exam_session.participant_id
                exam_reference = exam_session.exam_reference
                policy_config_id = exam_session.policy_config_id
                allowed_reference_materials = (
                    exam_session.allowed_reference_materials.value
                    if hasattr(exam_session.allowed_reference_materials, "value")
                    else str(exam_session.allowed_reference_materials)
                )
                permitted_material_details = dict(
                    exam_session.permitted_material_details or {}
                )
            finally:
                db.close()

            delivery = DeliveryService(
                ack_grace_seconds=deps.heartbeat_timeout_seconds,
            )

            # --------------------------------------------------------------
            # 3a. Spin up the dispatcher + persistence worker
            # --------------------------------------------------------------
            # The FrameDispatcher is per-session.  It runs in its own thread,
            # draining the shared TelemetryEventBuffer, invoking the
            # inference runners, and pushing FlagDecision objects to the
            # FlagPersistenceWorker.  The persistence worker then writes
            # the Flag + TelemetryEvent rows to Postgres and fires the
            # kill-switch callback if a CRITICAL flag with
            # triggered_termination=True was raised.
            from proctoring_engine.fusion.aggregator import (
                PolicySnapshot,
                SessionContext,
            )
            from proctoring_engine.orchestration._flag_persistence_worker import (
                FlagPersistenceWorker,
            )
            from proctoring_engine.orchestration._frame_dispatcher import (
                FrameDispatcher,
                FrameDispatcherConfig,
            )

            # Load exemptions and enrollment embedding off the event loop when
            # live DB policy lookup is active (keeps sync DB I/O off the loop
            # and binds them once into the frozen SessionContext).
            handshake_exemptions: Any = frozenset()
            handshake_embedding: list[float] | None = None
            if not use_hardcoded_policy:
                from datetime import datetime as _dt, timezone as _tz
                from proctoring_engine.fusion.policy_store import (
                    load_enrollment_embedding,
                    load_exemptions_for_participant,
                )

                def _load_handshake_context() -> tuple[Any, list[float] | None]:
                    ctx_db = deps.get_db()
                    try:
                        ex = (
                            load_exemptions_for_participant(
                                ctx_db,
                                early_participant_id,
                                exam_reference=early_exam_reference,
                                now=_dt.now(_tz.utc),
                            )
                            if deps.exemptions_factory is None
                            else frozenset()
                        )
                        emb = load_enrollment_embedding(ctx_db, early_participant_id)
                        return ex, emb
                    finally:
                        ctx_db.close()

                handshake_exemptions, handshake_embedding = await asyncio.to_thread(
                    _load_handshake_context
                )

            exemptions = (
                deps.exemptions_factory(participant_id)
                if deps.exemptions_factory is not None
                else handshake_exemptions
            )
            context = SessionContext(
                exam_session_id=_uuid.UUID(claims.session_id),
                participant_id=participant_id,
                exam_reference=exam_reference,
                policy_config_id=policy_config_id,
                allowed_reference_materials=allowed_reference_materials,
                permitted_material_details=permitted_material_details,
                exemptions=exemptions,
                enrollment_embedding=handshake_embedding,
                policy_snapshot=policy_snapshot,
            )
            from proctoring_engine.fusion.state_store import (
                clear_termination_flags_for_reinstate,
                latest_overturned_review,
                rehydrate_snapshot_from_db,
            )

            # Rehydrate aggregator state: Redis/hot store first, Postgres
            # fallback on cache miss so a pod restart or cache flush never
            # resets a student's strike history.  DB is already closed
            # while awaiting the hot-store read.
            try:
                initial_snapshot = await asyncio.to_thread(
                    agg_state_store.load, claims.session_id
                )
            except Exception:
                logger.exception(
                    "Failed to load aggregator snapshot from hot store for "
                    "session %s; falling back to database reconstruction.",
                    claims.session_id,
                )
                initial_snapshot = None
            cache_miss = initial_snapshot is None

            def _load_db_rehydration() -> tuple[bool, dict[str, Any] | None, str | None]:
                db_rehydrate = deps.get_db()
                try:
                    rehydrated_session = _lookup_session(
                        db_rehydrate, claims.session_id
                    )
                    if rehydrated_session is None:
                        return False, None, None
                    overturned = (
                        latest_overturned_review(db_rehydrate, rehydrated_session.id)
                        if session_status_value == SessionStatus.REINSTATED.value
                        else None
                    )
                    reinstate_id = overturned[0] if overturned is not None else None
                    rebuilt = (
                        rehydrate_snapshot_from_db(
                            db_rehydrate,
                            rehydrated_session,
                            policy=policy_snapshot,
                        )
                        if cache_miss
                        else None
                    )
                    return True, rebuilt, reinstate_id
                finally:
                    db_rehydrate.close()

            latest_reinstate_id: str | None = None
            if cache_miss or session_status_value == SessionStatus.REINSTATED.value:
                still_connectable, rebuilt_snap, latest_reinstate_id = (
                    await asyncio.to_thread(_load_db_rehydration)
                )
                if not still_connectable:
                    await _close_ws(websocket, 
                        code=WS_CLOSE_SESSION_INVALID,
                        reason="Session not found or in terminal state.",
                    )
                    return
                if cache_miss:
                    initial_snapshot = rebuilt_snap

            if (
                initial_snapshot is not None
                and session_status_value == SessionStatus.REINSTATED.value
                and latest_reinstate_id is not None
                and initial_snapshot.get("last_reinstate_id") != latest_reinstate_id
            ):
                initial_snapshot = clear_termination_flags_for_reinstate(
                    initial_snapshot, reinstate_id=latest_reinstate_id
                )
                try:
                    await asyncio.to_thread(
                        agg_state_store.save, claims.session_id, initial_snapshot
                    )
                except Exception:
                    logger.exception(
                        "Failed to persist reinstated aggregator snapshot for %s.",
                        claims.session_id,
                    )
            elif cache_miss and initial_snapshot is not None:
                try:
                    await asyncio.to_thread(
                        agg_state_store.save, claims.session_id, initial_snapshot
                    )
                except Exception:
                    logger.exception(
                        "Failed to warm aggregator snapshot cache for %s.",
                        claims.session_id,
                    )

            dispatcher_config = FrameDispatcherConfig(
                policy_snapshot=policy_snapshot,
                context=context,
                identity_backend_unavailable=identity_backend_unavailable,
                state_store=agg_state_store,
                initial_snapshot=initial_snapshot,
            )
            # Per-connection buffer so concurrent exam sessions never steal or
            # cross-contaminate each other's buffered telemetry events.
            session_buffer = TelemetryEventBuffer(maxlen=deps.event_buffer.maxlen)
            dispatcher = FrameDispatcher(
                config=dispatcher_config,
                event_buffer=session_buffer,
            )

            # The kill-switch callback runs on the persistence-worker
            # thread; it must hand the kill-switch back to the asyncio
            # loop without awaiting (no event loop on that thread).
            # ``loop.call_soon_threadsafe`` enqueues the delivery on the
            # asyncio loop running the WS handler.  ``_kill_switch_queue``
            # is drained by the ``_kill_switch_drain_loop`` task.
            import asyncio as _asyncio

            loop = _asyncio.get_running_loop()
            kill_switch_queue: _asyncio.Queue = _asyncio.Queue()

            def _on_kill_switch(flag_id: str, reason: str) -> None:
                try:
                    loop.call_soon_threadsafe(
                        kill_switch_queue.put_nowait, (flag_id, reason)
                    )
                except Exception:
                    logger.exception(
                        "Failed to enqueue kill-switch for flag %s.", flag_id
                    )

            persistence_worker = FlagPersistenceWorker(
                dispatcher=dispatcher,
                get_db=deps.get_db,
                on_kill_switch=_on_kill_switch,
            )

            dispatcher.start()
            persistence_worker.start()

            heartbeat_state: dict[str, float] = {
                "last_pong_at": time.monotonic(),
            }

            # Start the heartbeat task.
            heartbeat_task = asyncio.create_task(
                _heartbeat_loop(
                    websocket,
                    interval=deps.heartbeat_interval_seconds,
                    timeout=deps.heartbeat_timeout_seconds,
                    heartbeat_state=heartbeat_state,
                )
            )

            # Spawn the kill-switch drain task.  It reads from
            # ``kill_switch_queue`` (populated by the persistence worker
            # via ``call_soon_threadsafe``) and sends the kill-switch
            # message over the WS using the existing ``DeliveryService``
            # for ``flag_id`` tracking.
            kill_switch_state: dict[str, Any] = {
                "sent": False,
                "grace_task": None,
                "closed": False,
                "sent_recorded": asyncio.Event(),
                "delivery_lock": asyncio.Lock(),
            }

            kill_switch_drain_task = _start_kill_switch_drain(
                websocket=websocket,
                delivery=delivery,
                kill_switch_queue=kill_switch_queue,
                kill_switch_state=kill_switch_state,
                close_grace_seconds=deps.kill_switch_close_grace_seconds,
                get_db=deps.get_db,
            )

            try:
                # Refresh lease right after startup/activation so handshake
                # latency does not consume the first heartbeat window.
                if not await lease_store.renew(claims.session_id, conn_id):
                    await _close_ws(websocket, 
                        code=WS_CLOSE_HEARTBEAT_TIMEOUT,
                        reason="Connection lease expired.",
                    )
                    return
                heartbeat_state["last_pong_at"] = time.monotonic()
                ready_msg = SessionReadyDeliver(
                    payload=SessionReadyPayload(
                        session_id=str(session_id_uuid),
                        status=session_status_value,
                    )
                )
                await websocket.send_json(ready_msg.to_json_dict())
                WS_ACTIVE_CONNECTIONS.inc()
                active_counted = True
                await _message_loop(
                    websocket=websocket,
                    claims=claims,
                    delivery=delivery,
                    event_buffer=session_buffer,
                    kill_switch_state=kill_switch_state,
                    get_db=deps.get_db,
                    lease_store=lease_store,
                    conn_id=conn_id,
                    heartbeat_state=heartbeat_state,
                )
            except WebSocketDisconnect:
                logger.info(
                    "WebSocket disconnected for session %s.", claims.session_id
                )
            except Exception:
                logger.exception(
                    "Unexpected error in WebSocket handler for session %s.",
                    claims.session_id,
                )
            finally:
                if locals().get("active_counted"):
                    WS_ACTIVE_CONNECTIONS.dec()
                kill_switch_state["closed"] = True
                # Cancel any pending kill-switch close grace timer.
                grace_task = kill_switch_state.get("grace_task")
                if grace_task is not None:
                    grace_task.cancel()
                    kill_switch_state["grace_task"] = None
                    try:
                        await grace_task
                    except asyncio.CancelledError:
                        pass
                # Cancel the kill-switch drain task first so it stops
                # trying to send on a closing WS.
                kill_switch_drain_task.cancel()
                try:
                    await kill_switch_drain_task
                except asyncio.CancelledError:
                    pass
                # Stop the dispatcher first so it stops producing flags,
                # then stop the persistence worker.  Both run in their own
                # threads with bounded drain timeouts to avoid blocking shutdown.
                dispatcher.stop(timeout=5.0)
                persistence_worker.stop(timeout=5.0)
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass
        finally:
            if lease_held:
                try:
                    await lease_store.release(claims.session_id, conn_id)
                except Exception:
                    logger.exception(
                        "Failed to release connection lease for session %s.",
                        claims.session_id,
                    )

    return router


# ---------------------------------------------------------------------------
# Heartbeat loop
# ---------------------------------------------------------------------------

async def _close_ws(
    websocket: WebSocket, *, code: int, reason: str = ""
) -> None:
    """Record the bounded close code metric and transmit the WS close frame."""
    record_ws_close(code)
    await websocket.close(code=code, reason=reason)


async def _heartbeat_loop(
    websocket: WebSocket,
    *,
    interval: float,
    timeout: float,
    heartbeat_state: dict[str, float],
) -> None:
    """Send application-level JSON pings and enforce pong timeout.

    Runs as a background ``asyncio.Task`` for the lifetime of the
    connection.  If no pong is received within ``timeout`` seconds
    (measured via ``time.monotonic() - heartbeat_state["last_pong_at"]``),
    or if sending the ping times out, the connection is closed with
    :data:`WS_CLOSE_HEARTBEAT_TIMEOUT`.
    """

    try:
        while True:
            await asyncio.sleep(interval)
            if time.monotonic() - heartbeat_state["last_pong_at"] > timeout:
                logger.warning("Heartbeat pong timeout; closing connection.")
                try:
                    await _close_ws(websocket, 
                        code=WS_CLOSE_HEARTBEAT_TIMEOUT,
                        reason="Heartbeat timeout.",
                    )
                except Exception:
                    pass
                return
            try:
                # FastAPI / Starlette exposes send/receive_bytes but
                # the standard WebSocket ping/pong is handled at the
                # ASGI server level (uvicorn).  We send an application-
                # level ping as a JSON message; the client responds
                # with a type: "pong" message.
                await asyncio.wait_for(
                    websocket.send_json({"type": "ping"}),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("Heartbeat send timeout; closing connection.")
                try:
                    await _close_ws(websocket, 
                        code=WS_CLOSE_HEARTBEAT_TIMEOUT,
                        reason="Heartbeat timeout.",
                    )
                except Exception:
                    pass
                return
            except Exception:
                # Connection already closed.
                return
    except asyncio.CancelledError:
        return


# ---------------------------------------------------------------------------
# Message loop
# ---------------------------------------------------------------------------

def _record_delivery_event(
    get_db: Callable[[], Session] | None,
    *,
    flag_id: str,
    channel: str,
    status: DeliveryStatus,
    answered_questions: int | None = None,
    detail: str | None = None,
) -> None:
    """Append an immutable ``TerminationDeliveryEvent`` row for ``flag_id``.

    Failures are logged and swallowed so audit-event recording never
    prevents sending or acknowledging a kill-switch.
    """
    if get_db is None:
        return
    try:
        from datetime import datetime as _dt, timezone as _tz
        from proctoring_engine.models import (
            TerminationDeliveryEvent,
            TerminationRecord,
        )

        fid = _uuid.UUID(flag_id)
        db = get_db()
        try:
            termination = (
                db.query(TerminationRecord)
                .filter(TerminationRecord.triggering_flag_id == fid)
                .order_by(
                    TerminationRecord.created_at.desc(),
                    TerminationRecord.id.desc(),
                )
                .first()
            )
            if termination is None:
                logger.warning(
                    "No TerminationRecord found for flag_id=%s; skipping "
                    "delivery event (%s/%s).",
                    flag_id,
                    channel,
                    status.value,
                )
                return
            db.add(
                TerminationDeliveryEvent(
                    termination_record_id=termination.id,
                    channel=channel,
                    status=status,
                    answered_questions=answered_questions,
                    detail=detail,
                    occurred_at=_dt.now(_tz.utc),
                )
            )
            db.commit()
        finally:
            db.close()
    except Exception:
        logger.exception(
            "Failed to record TerminationDeliveryEvent for flag %s (%s/%s).",
            flag_id,
            channel,
            status.value,
        )


def _start_kill_switch_drain(
    *,
    websocket: WebSocket,
    delivery: DeliveryService,
    kill_switch_queue: asyncio.Queue,
    kill_switch_state: dict[str, Any] | None = None,
    close_grace_seconds: float = 5.0,
    get_db: Callable[[], Session] | None = None,
) -> asyncio.Task:
    """Spawn a task that drains ``kill_switch_queue`` and sends the
    kill-switch messages over the WebSocket.

    Each queue item is a ``(flag_id, reason)`` tuple.  The drain
    task:

    1. Calls ``delivery.prepare_kill_switch(flag_id, reason)`` to
       build the kill-switch message and register it as pending.
    2. Sends the message via ``websocket.send_json(...)``.
    3. Marks ``kill_switch_state["sent"] = True`` so subsequent
       telemetry frames are ignored and schedules a grace-timeout
       close in case the client never sends ``kill_switch_ack``.

    Returns the task handle so the caller can cancel it on disconnect.
    """

    async def _close_after_grace() -> None:
        try:
            await asyncio.sleep(close_grace_seconds)
            if kill_switch_state is not None and kill_switch_state.get("closed"):
                return
            logger.info(
                "Closing WebSocket after kill-switch grace timeout (%.2fs).",
                close_grace_seconds,
            )
            await _close_ws(websocket, 
                code=WS_CLOSE_SESSION_INVALID,
                reason="Session terminated.",
            )
        except asyncio.CancelledError:
            return
        except Exception:
            # Connection may already be closed.
            return

    async def _drain() -> None:
        while True:
            flag_id, reason = await kill_switch_queue.get()
            if kill_switch_state is not None and kill_switch_state.get("closed"):
                continue
            try:
                msg = delivery.prepare_kill_switch(flag_id, reason)
            except Exception:
                logger.exception(
                    "Failed to prepare kill-switch for flag %s.", flag_id,
                )
                continue
            if kill_switch_state is not None:
                kill_switch_state["sent"] = True
            try:
                await websocket.send_json(msg.to_json_dict())
            except Exception as exc:
                if kill_switch_state is not None and not kill_switch_state.get("closed"):
                    kill_switch_state["sent"] = False
                logger.exception(
                    "Failed to send kill-switch for flag %s; "
                    "WS is likely closed.", flag_id,
                )
                await asyncio.to_thread(
                    _record_delivery_event,
                    get_db,
                    flag_id=flag_id,
                    channel="client",
                    status=DeliveryStatus.FAILED,
                    detail=str(exc)[:512],
                )
                continue
            logger.info(
                "Kill-switch sent for flag %s (reason=%s).",
                flag_id, reason,
            )
            delivery_lock = (
                kill_switch_state.get("delivery_lock")
                if kill_switch_state is not None
                else None
            )
            sent_recorded = (
                kill_switch_state.get("sent_recorded")
                if kill_switch_state is not None
                else None
            )
            try:
                if delivery_lock is not None:
                    async with delivery_lock:
                        await asyncio.to_thread(
                            _record_delivery_event,
                            get_db,
                            flag_id=flag_id,
                            channel="client",
                            status=DeliveryStatus.SENT,
                            detail=reason,
                        )
                else:
                    await asyncio.to_thread(
                        _record_delivery_event,
                        get_db,
                        flag_id=flag_id,
                        channel="client",
                        status=DeliveryStatus.SENT,
                        detail=reason,
                    )
            finally:
                if sent_recorded is not None:
                    sent_recorded.set()
            if (
                kill_switch_state is not None
                and not kill_switch_state.get("closed")
                and kill_switch_state.get("grace_task") is None
            ):
                kill_switch_state["grace_task"] = asyncio.create_task(
                    _close_after_grace(),
                    name="KillSwitchCloseGrace",
                )

    return asyncio.create_task(_drain(), name="KillSwitchDrain")


async def _message_loop(
    *,
    websocket: WebSocket,
    claims: SessionClaims,
    delivery: DeliveryService,
    event_buffer: TelemetryEventBuffer,
    kill_switch_state: dict[str, Any] | None = None,
    get_db: Callable[[], Session] | None = None,
    lease_store: ConnectionLeaseStore | None = None,
    conn_id: str | None = None,
    heartbeat_state: dict[str, float] | None = None,
) -> None:
    """Receive, validate, buffer, and ack client messages."""

    while True:
        raw_text = await websocket.receive_text()

        # -- Parse JSON ------------------------------------------------
        try:
            raw: dict[str, Any] = json.loads(raw_text)
        except json.JSONDecodeError:
            await _close_ws(websocket, 
                code=WS_CLOSE_PROTOCOL_ERROR,
                reason="Invalid JSON.",
            )
            return

        # -- Record client pong and renew connection lease -------------
        if raw.get("type") == "pong":
            if heartbeat_state is not None:
                heartbeat_state["last_pong_at"] = time.monotonic()
            if lease_store is not None and conn_id is not None:
                renewed = await lease_store.renew(claims.session_id, conn_id)
                if not renewed:
                    logger.warning(
                        "Connection lease lost during pong renewal for "
                        "session %s; closing socket.",
                        claims.session_id,
                    )
                    await _close_ws(websocket, 
                        code=WS_CLOSE_HEARTBEAT_TIMEOUT,
                        reason="Connection lease expired.",
                    )
                    return
            continue

        # -- Reply to client-initiated ping heartbeats -----------------
        if raw.get("type") == "ping":
            await websocket.send_json({"type": "pong"})
            continue

        # -- Parse into typed envelope ---------------------------------
        try:
            message = parse_client_message(raw)
        except EnvelopeValidationError as exc:
            await _close_ws(websocket, 
                code=WS_CLOSE_PROTOCOL_ERROR,
                reason=str(exc)[:120],  # Truncate for the close frame.
            )
            return

        # -- Verify session_id matches the token -----------------------
        if message.session_id != claims.session_id:
            await _close_ws(websocket, 
                code=WS_CLOSE_SESSION_MISMATCH,
                reason="session_id in message does not match token.",
            )
            return

        # -- Handle kill-switch ack ------------------------------------
        if isinstance(message, KillSwitchAcknowledge):
            flag_id = message.payload.flag_id
            matched = delivery.record_kill_switch_ack(flag_id)
            if matched:
                if kill_switch_state is not None:
                    kill_switch_state["closed"] = True
                logger.info(
                    "Kill-switch ack received for flag %s in session %s.",
                    flag_id,
                    claims.session_id,
                )
                # Wait for the SENT delivery event write to finish so
                # ACKNOWLEDGED always carries a later timestamp and commit order.
                sent_recorded = (
                    kill_switch_state.get("sent_recorded")
                    if kill_switch_state is not None
                    else None
                )
                if sent_recorded is not None and not sent_recorded.is_set():
                    try:
                        await asyncio.wait_for(sent_recorded.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
                delivery_lock = (
                    kill_switch_state.get("delivery_lock")
                    if kill_switch_state is not None
                    else None
                )
                if delivery_lock is not None:
                    async with delivery_lock:
                        await asyncio.to_thread(
                            _record_delivery_event,
                            get_db,
                            flag_id=flag_id,
                            channel="client",
                            status=DeliveryStatus.ACKNOWLEDGED,
                            answered_questions=message.payload.answered_questions,
                        )
                else:
                    await asyncio.to_thread(
                        _record_delivery_event,
                        get_db,
                        flag_id=flag_id,
                        channel="client",
                        status=DeliveryStatus.ACKNOWLEDGED,
                        answered_questions=message.payload.answered_questions,
                    )
            # Always ack the ack to the client.
            ack = delivery.next_ack()
            await websocket.send_json(ack.to_json_dict())
            # Close the socket cleanly only when the ack matched the pending
            # kill-switch; stale/bogus flag_ids must leave the grace timer
            # running so the real ack can still arrive.
            if matched:
                grace_task = (
                    kill_switch_state.get("grace_task")
                    if kill_switch_state is not None
                    else None
                )
                if grace_task is not None:
                    grace_task.cancel()
                    kill_switch_state["grace_task"] = None
                    try:
                        await grace_task
                    except asyncio.CancelledError:
                        pass
                await _close_ws(websocket, 
                    code=WS_CLOSE_SESSION_INVALID,
                    reason="Session terminated.",
                )
                return
            continue

        # -- Ignore telemetry after kill-switch has been delivered -----
        if kill_switch_state and kill_switch_state.get("sent"):
            logger.debug(
                "Ignoring post-kill-switch message type=%s for session %s.",
                message.type,
                claims.session_id,
            )
            continue

        # -- Buffer the telemetry event --------------------------------
        event_buffer.push(message)

        # -- Send ack --------------------------------------------------
        ack = delivery.next_ack()
        await websocket.send_json(ack.to_json_dict())
