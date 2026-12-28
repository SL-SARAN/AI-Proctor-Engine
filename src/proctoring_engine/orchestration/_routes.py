"""FastAPI router for the API / orchestration layer.

Implements the routes from
:mod:`docs/07-api-orchestration-design.md` §1:

* ``GET  /sessions/{id}/status``  — student or admin reads the
  current session status (consent + lifecycle).
* ``POST /sessions/{id}/terminate``  — internal-only termination
  route.  Authorised by the
  :func:`proctoring_engine.orchestration._auth.require_internal_terminate_token`
  shared secret; rejects LTI session tokens (the locked invariant).
* ``POST /admin/policy-config``  — INSERT a new ``PolicyConfig``
  version row, optionally retire the previous active row in the
  same transaction.
* ``GET  /admin/policy-config``  — list all rows (admin view of
  the version history).
* ``POST /admin/accommodation-exemptions``  — INSERT a new
  accommodation exemption.
* ``GET  /admin/accommodation-exemptions``  — list exemptions,
  optionally filtered by participant or object class.
* ``GET  /admin/flags/{session_id}``  — review queue: list every
  ``Flag`` for a session, joined with ``EvidenceArtifact`` and
  ``ProctorReview`` rows.
* ``POST /admin/flags/{flag_id}/review``  — INSERT a
  ``ProctorReview`` row (append-only; never mutates the
  ``Flag`` row).

Plus one deferred-gap route from
:mod:`ARCHITECTURE.md` §7: ``POST
/sessions/{id}/flags/{flag_id}/evidence`` — the client-driven
evidence flush path that triggers ``seal_evidence_for_flag``.

The router is built via :func:`build_orchestration_router(deps)` so
tests can swap in their own ``get_db`` factory, settings, and
:class:`EvidenceStore` instance.  Every route returns the closed
error-code envelope on failure (see :data:`_ERROR_HTTP`).
"""

from __future__ import annotations

import logging
import uuid as _uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proctoring_engine.fusion.policy_store import PolicyConfigCache

from proctoring_engine.config import get_settings
from proctoring_engine.lti.roles import AppRole

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Header,
    HTTPException,
    Path,
    Query,
    UploadFile,
    status,
)
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from proctoring_engine.evidence._protocol import EvidenceStore
from proctoring_engine.evidence.service import SealEvidenceRequest
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.models import (
    AdminRole,
    AdminUser,
    ExamSession,
    OverrideRequestStatus,
    SessionStatus,
    TerminationRecord,
)
from proctoring_engine.orchestration._admin_service import (
    AdminUserNotFoundError,
    ExemptionValidationError,
    FlagNotFoundError,
    OverrideNotFoundError,
    PolicyVersioningError,
    ReviewTransitionError,
    SelfApprovalOrRoleError,
    approve_identity_override_request,
    assert_session_exists,
    create_exemption,
    create_identity_override_request,
    create_policy_version,
    list_exemptions,
    list_flags_for_session,
    list_identity_override_requests,
    list_policy_configs,
    record_proctor_review,
    reject_identity_override_request,
    update_admin_user_role,
)
from proctoring_engine.orchestration._auth import (
    parse_bearer,
    require_admin_role,
    require_internal_terminate_token,
    require_session_owner_or_admin,
)
from proctoring_engine.orchestration._evidence_service import (
    EvidenceAlreadySealedError,
    EvidenceBlobTooLargeError,
    seal_evidence_for_flag,
)
from proctoring_engine.orchestration._errors import (
    _ERROR_HTTP,
    http_error as _http_error,
)
from proctoring_engine.orchestration._flag_persistence import (
    FlagPersistenceError,
    assert_flag_present,
)
from proctoring_engine.orchestration._lms_delivery import (
    LmsDeliveryAlreadyDeliveredError,
    LmsDeliveryNotFoundError,
    list_lms_deliveries_for_session,
    retry_lms_delivery,
)
from proctoring_engine.orchestration._schemas import (
    AccommodationExemptionResponse,
    AdminUserResponse,
    CreateExemptionRequest,
    CreateIdentityOverrideRequest,
    CreatePolicyConfigRequest,
    CreateProctorReviewRequest,
    FlagListResponse,
    FlagReviewResponse,
    IdentityOverrideResponse,
    LmsDeliveryOutboxResponse,
    PolicyConfigResponse,
    ProctorReviewCreatedResponse,
    SealEvidenceApiRequest,
    SealEvidenceApiResponse,
    SessionStatusResponse,
    TerminateRequest,
    TerminateResponse,
    UpdateAdminRoleRequest,
)
from proctoring_engine.orchestration._settings import OrchestrationSettings
from proctoring_engine.orchestration._state_machine import (
    InvalidSessionTransition,
    apply_transition,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Router dependencies (test-injectable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _OrchestrationDeps:
    """The dependencies :func:`build_orchestration_router` threads
    into the route handlers.

    Mirrors ``_RouterDeps`` from the LTI layer — the same pattern of
    explicit, test-injectable wiring.  A route handler that needs the
    ``EvidenceStore`` reads it from ``deps.evidence_store``, not
    from a hidden module-level global.
    """

    settings: OrchestrationSettings
    lti_settings: LtiSettings
    get_db: Callable[[], Session]
    evidence_store: EvidenceStore
    live_ws_policy_wired: bool = False
    policy_cache: PolicyConfigCache | None = None

    @property
    def default_retention_seconds(self) -> int:
        return self.settings.retention_default_seconds


# Dependency-callable closures — built once per router so the per-request
# FastAPI dependency-injection machinery can bind them at the right
# request scope.  Each one closes over ``deps`` and produces a callable
# matching FastAPI's ``Depends`` signature for that specific
# authentication / authorization decision.


def _make_internal_terminate_dependency(deps: _OrchestrationDeps):
    def _dep(authorization: str | None = Header(default=None)) -> None:
        require_internal_terminate_token(
            settings=deps.settings, authorization=authorization
        )

    return _dep


def _make_admin_role_dependency(deps: _OrchestrationDeps):
    def _dep(authorization: str | None = Header(default=None)):
        return require_admin_role(
            settings=deps.lti_settings,
            get_db=deps.get_db,
            authorization=authorization,
        )

    return _dep


def _make_session_owner_or_admin_dependency(deps: _OrchestrationDeps):
    def _dep(
        session_id: str = Path(..., min_length=1),
        authorization: str | None = Header(default=None),
    ):
        return require_session_owner_or_admin(
            settings=deps.lti_settings,
            get_db=deps.get_db,
            session_id=session_id,
            authorization=authorization,
        )

    return _dep


def build_orchestration_router(deps: _OrchestrationDeps) -> APIRouter:
    """Build the orchestration router.

    Returns a FastAPI :class:`APIRouter` with the routes from
    :mod:`docs/07-api-orchestration-design.md` §1 plus the
    client-driven evidence flush route.  The router is not wired to
    a database session globally; the session is requested via
    ``deps.get_db`` so the integration test can swap in a
    transactional session.
    """

    router = APIRouter(tags=["orchestration"])

    internal_terminate_dep = _make_internal_terminate_dependency(deps)
    admin_role_dep = _make_admin_role_dependency(deps)
    session_owner_dep = _make_session_owner_or_admin_dependency(deps)

    # ------------------------------------------------------------------
    # GET /sessions/{session_id}/status
    # ------------------------------------------------------------------

    @router.get(
        "/sessions/{session_id}/status",
        response_model=SessionStatusResponse,
    )
    def get_session_status(
        ctx: tuple[Any, ExamSession] = Depends(session_owner_dep),
    ) -> SessionStatusResponse:
        from sqlalchemy.orm import object_session

        claims, exam_session = ctx
        attached_db = object_session(exam_session)
        owns_db = attached_db is None
        db = deps.get_db() if owns_db else attached_db
        try:
            deliveries = list_lms_deliveries_for_session(db, exam_session.id)
            latest = deliveries[0] if deliveries else None
            latest_status = (
                latest.status.value
                if latest is not None and hasattr(latest.status, "value")
                else (str(latest.status) if latest is not None else None)
            )
            # Never leak internal error strings (callback URLs, TLS errors,
            # upstream LMS HTTP bodies) or outbox UUIDs to learner tokens.
            is_privileged = claims.role in (
                AppRole.ADMIN,
                AppRole.PROCTOR,
                AppRole.INSTRUCTOR,
            )
            return SessionStatusResponse(
                session_id=exam_session.id,
                status=exam_session.status.value,
                consent_recorded=exam_session.consent_recorded_at is not None,
                started_at=exam_session.started_at,
                ended_at=exam_session.ended_at,
                retention_expires_at=exam_session.retention_expires_at,
                accumulated_medium_score=float(
                    exam_session.accumulated_medium_score
                ),
                lms_delivery_status=latest_status,
                last_delivery_error=(
                    latest.last_error
                    if (is_privileged and latest is not None)
                    else None
                ),
                lms_delivery_attempt_count=(
                    latest.attempt_count
                    if (is_privileged and latest is not None)
                    else 0
                ),
                lms_delivery_outbox_id=(
                    latest.id
                    if (is_privileged and latest is not None)
                    else None
                ),
            )
        finally:
            if owns_db:
                db.close()

    # ------------------------------------------------------------------
    # /admin/sessions/{session_id}/lms-delivery  &  manual retry
    # ------------------------------------------------------------------

    @router.get(
        "/admin/sessions/{session_id}/lms-delivery",
        response_model=list[LmsDeliveryOutboxResponse],
    )
    def get_session_lms_delivery(
        session_id: _uuid.UUID = Path(...),
        _admin: AdminUser = Depends(admin_role_dep),
    ) -> list[LmsDeliveryOutboxResponse]:
        db = deps.get_db()
        try:
            assert_session_exists(db, session_id)
            rows = list_lms_deliveries_for_session(db, session_id)
            return [LmsDeliveryOutboxResponse.from_orm(row) for row in rows]
        except FlagNotFoundError as exc:
            raise _http_error("session_not_found", str(exc)) from exc
        finally:
            db.close()

    @router.post(
        "/admin/lms-delivery/{outbox_id}/retry",
        response_model=LmsDeliveryOutboxResponse,
    )
    def post_retry_lms_delivery(
        outbox_id: _uuid.UUID = Path(...),
        _admin: AdminUser = Depends(admin_role_dep),
    ) -> LmsDeliveryOutboxResponse:
        db = deps.get_db()
        try:
            row = retry_lms_delivery(db, outbox_id)
            return LmsDeliveryOutboxResponse.from_orm(row)
        except LmsDeliveryNotFoundError as exc:
            raise _http_error("lms_delivery_not_found", str(exc)) from exc
        except LmsDeliveryAlreadyDeliveredError as exc:
            raise _http_error(
                "lms_delivery_already_delivered", str(exc)
            ) from exc
        finally:
            db.close()

    # ------------------------------------------------------------------
    # POST /sessions/{session_id}/terminate  (internal)
    # ------------------------------------------------------------------

    @router.post(
        "/sessions/{session_id}/terminate",
        response_model=TerminateResponse,
    )
    def post_terminate(
        session_id: str = Path(..., min_length=1),
        request: TerminateRequest = Body(...),
        _internal: None = Depends(internal_terminate_dep),
    ) -> TerminateResponse:
        try:
            sid = _uuid.UUID(session_id)
        except ValueError as exc:
            raise _http_error(
                "session_not_found",
                f"session_id {session_id!r} is not a valid UUID",
            ) from exc
        flag_id = request.triggering_flag_id
        db = deps.get_db()
        try:
            session = db.get(ExamSession, sid)
            if session is None:
                raise _http_error(
                    "session_not_found",
                    f"no session with id {session_id!r}",
                )
            try:
                assert_flag_present(db, flag_id)
            except FlagPersistenceError as exc:
                raise _http_error("flag_not_found", str(exc)) from exc
            try:
                apply_transition(
                    session, SessionStatus.TERMINATED, db=db, commit=False
                )
            except InvalidSessionTransition as exc:
                db.rollback()
                raise _http_error(
                    "invalid_session_transition", str(exc)
                ) from exc
            session.ended_at = datetime.now(timezone.utc)
            termination = TerminationRecord(
                exam_session_id=session.id,
                triggering_flag_id=flag_id,
                reason=request.reason,
            )
            db.add(termination)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise _http_error(
                "evidence_seal_failed",
                f"termination insert failed: {exc.orig}",
            ) from exc
        except Exception:
            db.rollback()
            raise
        db.refresh(termination)
        return TerminateResponse(
            session_id=session.id,
            new_status=session.status.value,
            termination_record_id=termination.id,
            triggering_flag_id=flag_id,
        )

    # ------------------------------------------------------------------
    # /admin/policy-config
    # ------------------------------------------------------------------

    @router.post(
        "/admin/policy-config",
        response_model=PolicyConfigResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def post_policy_config(
        request: CreatePolicyConfigRequest = Body(...),
        admin: Any = Depends(admin_role_dep),
    ) -> PolicyConfigResponse:
        db = deps.get_db()
        try:
            result = create_policy_version(
                db,
                request=request,
                created_by=admin,
                now=datetime.now(timezone.utc),
            )
            new_policy_id = result.new_policy.id
            new_policy_name = result.new_policy.name
            superseded_id = result.superseded_previous_id
            new_is_active = bool(
                result.new_policy.is_active and result.new_policy.retired_at is None
            )
            response_model = PolicyConfigResponse.from_orm(
                result.new_policy,
                active_in_live_ws=bool(
                    deps.live_ws_policy_wired
                    and not get_settings().use_hardcoded_policy
                    and new_is_active
                ),
            )
        except PolicyVersioningError as exc:
            raise _http_error("policy_versioning_error", str(exc)) from exc
        finally:
            db.close()

        # Invalidate Redis/in-memory cache immediately after commit so new
        # sessions pick up the updated policy without waiting for TTL expiry.
        if deps.policy_cache is not None:
            from proctoring_engine.fusion.policy_store import (
                invalidate_policy_cache_keys,
            )

            affected_ids = [new_policy_id]
            if superseded_id is not None:
                affected_ids.append(superseded_id)
            invalidate_policy_cache_keys(
                deps.policy_cache,
                policy_ids=affected_ids,
                policy_names=(new_policy_name,),
            )

        return response_model

    @router.get(
        "/admin/policy-config",
        response_model=list[PolicyConfigResponse],
    )
    def get_policy_config(
        is_active: bool | None = Query(default=None),
        _admin: Any = Depends(admin_role_dep),
    ) -> list[PolicyConfigResponse]:
        db = deps.get_db()
        try:
            rows = list_policy_configs(db, is_active=is_active)
        finally:
            db.close()
        env_live = bool(
            deps.live_ws_policy_wired and not get_settings().use_hardcoded_policy
        )
        return [
            PolicyConfigResponse.from_orm(
                row,
                active_in_live_ws=bool(
                    env_live and row.is_active and row.retired_at is None
                ),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # /admin/accommodation-exemptions
    # ------------------------------------------------------------------

    @router.post(
        "/admin/accommodation-exemptions",
        response_model=AccommodationExemptionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def post_exemption(
        request: CreateExemptionRequest = Body(...),
        admin: Any = Depends(admin_role_dep),
    ) -> AccommodationExemptionResponse:
        try:
            exemption = create_exemption(
                deps.get_db(),
                request=request,
                approver=admin,
                now=datetime.now(timezone.utc),
            )
        except ExemptionValidationError as exc:
            raise _http_error(
                "exemption_validation_error", str(exc)
            ) from exc
        return AccommodationExemptionResponse.from_orm(exemption)

    @router.get(
        "/admin/accommodation-exemptions",
        response_model=list[AccommodationExemptionResponse],
    )
    def get_exemptions(
        participant_id: _uuid.UUID | None = Query(default=None),
        object_class: str | None = Query(default=None, min_length=1),
        _admin: Any = Depends(admin_role_dep),
    ) -> list[AccommodationExemptionResponse]:
        rows = list_exemptions(
            deps.get_db(),
            participant_id=participant_id,
            object_class=object_class,
        )
        return [
            AccommodationExemptionResponse.from_orm(row) for row in rows
        ]

    # ------------------------------------------------------------------
    # /admin/flags/{session_id}
    # ------------------------------------------------------------------

    @router.get(
        "/admin/flags/{session_id}",
        response_model=FlagListResponse,
    )
    def get_flags(
        session_id: _uuid.UUID = Path(...),
        include_suppressed: bool = Query(default=True),
        _admin: Any = Depends(admin_role_dep),
    ) -> FlagListResponse:
        db = deps.get_db()
        try:
            assert_session_exists(db, session_id)
        except FlagNotFoundError as exc:
            raise _http_error("session_not_found", str(exc)) from exc
        flags, omitted = list_flags_for_session(
            db,
            session_id=session_id,
            include_suppressed=include_suppressed,
        )
        out: list[FlagReviewResponse] = []
        for flag in flags:
            row = FlagReviewResponse.from_orm(
                flag, include_suppressed=include_suppressed
            )
            if row is not None:
                out.append(row)
        return FlagListResponse(
            session_id=session_id,
            flags=out,
            omitted_suppressed_count=omitted,
        )

    # ------------------------------------------------------------------
    # /admin/flags/{flag_id}/review
    # ------------------------------------------------------------------

    @router.post(
        "/admin/flags/{flag_id}/review",
        response_model=ProctorReviewCreatedResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def post_review(
        flag_id: _uuid.UUID = Path(...),
        request: CreateProctorReviewRequest = Body(...),
        admin: Any = Depends(admin_role_dep),
    ) -> ProctorReviewCreatedResponse:
        db = deps.get_db()
        try:
            result = record_proctor_review(
                db,
                flag_id=flag_id,
                decision_value=request.decision.value,
                notes=request.notes,
                reviewer=admin,
                now=datetime.now(timezone.utc),
            )
        except FlagNotFoundError as exc:
            db.rollback()
            raise _http_error("flag_not_found", str(exc)) from exc
        except ReviewTransitionError as exc:
            db.rollback()
            raise _http_error(
                "review_transition_error", str(exc)
            ) from exc
        return ProctorReviewCreatedResponse(
            id=result.review.id,
            flag_id=flag_id,
            decision=request.decision,
            session_status=result.session_status.value,
        )

    # ------------------------------------------------------------------
    # /admin/identity-override-requests
    # ------------------------------------------------------------------

    @router.post(
        "/admin/identity-override-requests",
        response_model=IdentityOverrideResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def post_create_identity_override_request(
        request: CreateIdentityOverrideRequest = Body(...),
        admin: AdminUser = Depends(admin_role_dep),
    ) -> IdentityOverrideResponse:
        try:
            override = create_identity_override_request(
                deps.get_db(),
                request,
                admin,
            )
        except ExemptionValidationError as exc:
            raise _http_error("exemption_validation_error", str(exc)) from exc
        return IdentityOverrideResponse.from_orm(override)

    @router.get(
        "/admin/identity-override-requests",
        response_model=list[IdentityOverrideResponse],
        status_code=status.HTTP_200_OK,
    )
    def get_list_identity_override_requests(
        exam_session_id: _uuid.UUID | None = Query(default=None),
        department: str | None = Query(default=None),
        status_filter: str | None = Query(default=None, alias="status"),
        admin: AdminUser = Depends(admin_role_dep),
    ) -> list[IdentityOverrideResponse]:
        status_enum = None
        if status_filter is not None:
            try:
                status_enum = OverrideRequestStatus(status_filter)
            except ValueError:
                pass
        results = list_identity_override_requests(
            deps.get_db(),
            exam_session_id=exam_session_id,
            department=department,
            status=status_enum,
        )
        return [IdentityOverrideResponse.from_orm(o) for o in results]

    @router.post(
        "/admin/identity-override-requests/{override_id}/approve",
        response_model=IdentityOverrideResponse,
        status_code=status.HTTP_200_OK,
    )
    def post_approve_identity_override_request(
        override_id: _uuid.UUID = Path(...),
        admin: AdminUser = Depends(admin_role_dep),
    ) -> IdentityOverrideResponse:
        try:
            override = approve_identity_override_request(
                deps.get_db(),
                override_id,
                admin,
            )
        except OverrideNotFoundError as exc:
            raise _http_error("identity_override_not_found", str(exc)) from exc
        except SelfApprovalOrRoleError as exc:
            code = (
                "self_approval_rejected"
                if ("self" in str(exc).lower() or "own" in str(exc).lower())
                else "role_unauthorized"
            )
            raise _http_error(code, str(exc)) from exc
        return IdentityOverrideResponse.from_orm(override)

    @router.post(
        "/admin/identity-override-requests/{override_id}/reject",
        response_model=IdentityOverrideResponse,
        status_code=status.HTTP_200_OK,
    )
    def post_reject_identity_override_request(
        override_id: _uuid.UUID = Path(...),
        admin: AdminUser = Depends(admin_role_dep),
    ) -> IdentityOverrideResponse:
        try:
            override = reject_identity_override_request(
                deps.get_db(),
                override_id,
                admin,
            )
        except OverrideNotFoundError as exc:
            raise _http_error("identity_override_not_found", str(exc)) from exc
        return IdentityOverrideResponse.from_orm(override)
    # ------------------------------------------------------------------
    # /admin/users/{admin_user_id}/role
    # ------------------------------------------------------------------

    @router.post(
        "/admin/users/{admin_user_id}/role",
        response_model=AdminUserResponse,
        status_code=status.HTTP_200_OK,
    )
    def post_update_admin_role(
        admin_user_id: _uuid.UUID = Path(...),
        request: UpdateAdminRoleRequest = Body(...),
        admin: AdminUser = Depends(admin_role_dep),
    ) -> AdminUserResponse:
        try:
            target_role = AdminRole(request.role)
        except ValueError as exc:
            raise _http_error("role_unauthorized", f"Invalid role: {request.role}") from exc

        try:
            updated_user = update_admin_user_role(
                deps.get_db(),
                target_admin_id=admin_user_id,
                new_role=target_role,
                caller_admin=admin,
                reason=request.reason,
            )
        except AdminUserNotFoundError as exc:
            raise _http_error("admin_user_not_found", str(exc)) from exc
        except SelfApprovalOrRoleError as exc:
            code = (
                "self_approval_rejected"
                if ("self" in str(exc).lower() or "own" in str(exc).lower())
                else "role_unauthorized"
            )
            raise _http_error(code, str(exc)) from exc
        return AdminUserResponse.from_orm(updated_user)

    # ------------------------------------------------------------------
    # /sessions/{session_id}/flags/{flag_id}/evidence  (deferred §7 gap)
    # ------------------------------------------------------------------

    @router.post(
        "/sessions/{session_id}/flags/{flag_id}/evidence",
        response_model=SealEvidenceApiResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def post_seal_evidence(
        session_id: _uuid.UUID = Path(...),
        flag_id: _uuid.UUID = Path(...),
        artifact_type: str = Query(..., min_length=1),
        media_type: str = Query(..., min_length=1),
        capture_started_at: datetime = Query(...),
        capture_ended_at: datetime | None = Query(default=None),
        retention_expires_at: datetime | None = Query(default=None),
        blob: UploadFile = File(...),
        ctx: tuple[Any, ExamSession] = Depends(session_owner_dep),
    ) -> SealEvidenceApiResponse:
        claims, _exam_session = ctx
        # For learners, require the token's session_id claim to match the URL
        # session_id so a token from session A cannot seal blobs on session B.
        if claims.role == AppRole.LEARNER and claims.session_id != str(session_id):
            raise _http_error(
                "not_authorized",
                "the session token does not match the target session",
            )

        # Validate the metadata via the Pydantic schema so the wire
        # shape is locked even if a client passes an unexpected
        # ``artifact_type`` literal.
        try:
            payload = SealEvidenceApiRequest(
                artifact_type=artifact_type,  # type: ignore[arg-type]
                media_type=media_type,
                capture_started_at=capture_started_at,
                capture_ended_at=capture_ended_at,
                retention_expires_at=retention_expires_at,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "validation_error",
                    "message": (
                        exc.errors()[0]["msg"]
                        if exc.errors()
                        else "validation_error"
                    ),
                },
            ) from exc

        effective_retention = (
            payload.retention_expires_at
            if payload.retention_expires_at is not None
            else datetime.now(timezone.utc)
            + timedelta(seconds=deps.default_retention_seconds)
        )

        blob_bytes = await blob.read()
        db = deps.get_db()
        try:
            result = seal_evidence_for_flag(
                db,
                deps.evidence_store,
                request=SealEvidenceRequest(
                    flag_id=flag_id,
                    exam_session_id=session_id,
                    artifact_type=payload.artifact_type,
                    media_type=payload.media_type,
                    blob=blob_bytes,
                    capture_started_at=payload.capture_started_at,
                    capture_ended_at=payload.capture_ended_at,
                    retention_expires_at=effective_retention,
                ),
                default_retention_seconds=deps.default_retention_seconds,
                now=datetime.now(timezone.utc),
            )
        except PermissionError as exc:
            raise _http_error("not_authorized", str(exc)) from exc
        except EvidenceAlreadySealedError as exc:
            raise _http_error("evidence_already_sealed", str(exc)) from exc
        except EvidenceBlobTooLargeError as exc:
            raise _http_error("evidence_blob_too_large", str(exc)) from exc
        finally:
            db.close()

        return SealEvidenceApiResponse(
            evidence_artifact_id=result.artifact.id,
            flag_id=flag_id,
            storage_uri=result.artifact.storage_uri,
            content_sha256=result.artifact.content_sha256,
            byte_size=result.artifact.byte_size,
            media_type=result.artifact.media_type,
        )

    return router


# Re-export the small parser helper so tests can verify the
# Authorization-header shape directly.
__all__ = [
    "_ERROR_HTTP",
    "_OrchestrationDeps",
    "_http_error",
    "build_orchestration_router",
    "parse_bearer",
]