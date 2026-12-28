"""Unit & API tests for Step F: transactional LMS callback outbox & worker."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from proctoring_engine.evidence import InMemoryEvidenceStore
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.lti.session_token import issue_session_token
from proctoring_engine.models import (
    AdminRole,
    AdminUser,
    Base,
    DeliveryStatus,
    ExamSession,
    Flag,
    FlagSeverity,
    LmsDeliveryOutbox,
    LmsDeliveryStatus,
    Participant,
    PolicyConfig,
    SessionStatus,
    TerminationDeliveryEvent,
    TerminationRecord,
)
from proctoring_engine.orchestration import (
    OrchestrationSettings,
    build_orchestration_router,
)
from proctoring_engine.orchestration._lms_delivery import (
    LmsDeliveryResponse,
    process_due_lms_deliveries,
)
from proctoring_engine.orchestration._routes import _OrchestrationDeps
from proctoring_engine.orchestration._state_machine import apply_transition


def _make_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def _seed(factory, *, status: SessionStatus = SessionStatus.ACTIVE):
    now = datetime.now(timezone.utc)
    with factory() as db:
        p = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=f"student-{uuid.uuid4()}",
        )
        admin_ref = f"admin-{uuid.uuid4()}"
        admin_p = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=admin_ref,
        )
        admin = AdminUser(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=admin_ref,
            role=AdminRole.PROCTOR,
        )
        pol = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
        db.add_all([p, admin_p, admin, pol])
        db.flush()
        sess = ExamSession(
            participant_id=p.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="course-1:exam-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=status,
            consent_recorded_at=now,
            started_at=now,
            accumulated_medium_score=3.5,
        )
        db.add(sess)
        db.flush()
        flag = Flag(
            exam_session_id=sess.id,
            policy_config_id=pol.id,
            rule_code="second_person",
            severity=FlagSeverity.CRITICAL,
            confidence_score=0.95,
            confidence_lower=0.9,
            confidence_upper=0.99,
            triggered_termination=True,
            detail={},
        )
        db.add(flag)
        db.commit()
        return {
            "now": now,
            "participant_id": p.id,
            "admin_participant_id": admin_p.id,
            "session_id": sess.id,
            "flag_id": flag.id,
        }


class _RecordingTransport:
    def __init__(self, responses: list[LmsDeliveryResponse]):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict, str]] = []

    def send(self, url: str, *, payload: dict, idempotency_key: str) -> LmsDeliveryResponse:
        self.calls.append((url, payload, idempotency_key))
        return self._responses.pop(0)


def test_apply_transition_enqueues_outbox_atomically_for_terminated_and_completed() -> None:
    _, factory = _make_db()
    ids_term = _seed(factory, status=SessionStatus.ACTIVE)
    ids_comp = _seed(factory, status=SessionStatus.ACTIVE)

    # Terminated enqueues PENDING outbox row in the same transaction
    with factory() as db:
        sess = db.get(ExamSession, ids_term["session_id"])
        assert sess is not None
        apply_transition(sess, SessionStatus.TERMINATED, db=db, commit=False)
        db.rollback()

    with factory() as db:
        assert db.execute(select(LmsDeliveryOutbox)).scalars().all() == []
        sess = db.get(ExamSession, ids_term["session_id"])
        assert sess is not None
        assert sess.status == SessionStatus.ACTIVE
        apply_transition(sess, SessionStatus.TERMINATED, db=db, commit=True)

    with factory() as db:
        sess_c = db.get(ExamSession, ids_comp["session_id"])
        assert sess_c is not None
        apply_transition(sess_c, SessionStatus.COMPLETED, db=db, commit=True)

    with factory() as db:
        rows = db.execute(
            select(LmsDeliveryOutbox).order_by(LmsDeliveryOutbox.created_at.asc())
        ).scalars().all()
        assert len(rows) == 2
        by_session = {r.exam_session_id: r for r in rows}
        t_row = by_session[ids_term["session_id"]]
        c_row = by_session[ids_comp["session_id"]]

        assert t_row.target_status == "terminated"
        assert t_row.status == LmsDeliveryStatus.PENDING
        assert t_row.idempotency_key == f"{ids_term['session_id']}:{t_row.id}"
        assert t_row.payload["accumulated_medium_score"] == 3.5

        assert c_row.target_status == "completed"
        assert c_row.status == LmsDeliveryStatus.PENDING
        assert c_row.idempotency_key == f"{ids_comp['session_id']}:{c_row.id}"


def test_worker_delivers_with_idempotency_key_and_records_termination_event() -> None:
    _, factory = _make_db()
    ids = _seed(factory, status=SessionStatus.ACTIVE)
    with factory() as db:
        sess = db.get(ExamSession, ids["session_id"])
        assert sess is not None
        apply_transition(sess, SessionStatus.TERMINATED, db=db, commit=False)
        db.add(
            TerminationRecord(
                exam_session_id=sess.id,
                triggering_flag_id=ids["flag_id"],
                reason="second_person",
            )
        )
        db.commit()

    transport = _RecordingTransport([LmsDeliveryResponse(status_code=200)])
    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    processed = process_due_lms_deliveries(
        lambda: factory(),
        transport=transport,
        callback_url="https://lms.example.edu/webhooks/proctoring",
        now=now,
    )
    assert processed == 1
    assert len(transport.calls) == 1
    url, payload, idem_key = transport.calls[0]
    assert url == "https://lms.example.edu/webhooks/proctoring"
    assert payload["target_status"] == "terminated"

    with factory() as db:
        row = db.execute(select(LmsDeliveryOutbox)).scalar_one()
        assert row.idempotency_key == idem_key
        assert row.status == LmsDeliveryStatus.DELIVERED
        assert row.attempt_count == 1
        assert row.last_http_status == 200
        assert row.last_error is None
        assert row.delivered_at is not None

        events = db.execute(
            select(TerminationDeliveryEvent).where(
                TerminationDeliveryEvent.channel == "lms"
            )
        ).scalars().all()
        assert len(events) == 1
        assert events[0].status == DeliveryStatus.ACKNOWLEDGED


def test_worker_exponential_backoff_dead_letter_and_manual_retry_api() -> None:
    _, factory = _make_db()
    ids = _seed(factory, status=SessionStatus.ACTIVE)
    with factory() as db:
        sess = db.get(ExamSession, ids["session_id"])
        assert sess is not None
        apply_transition(sess, SessionStatus.TERMINATED, db=db, commit=True)
        outbox = db.execute(select(LmsDeliveryOutbox)).scalar_one()
        outbox.max_attempts = 2
        db.commit()
        outbox_id = outbox.id
        idem_key = outbox.idempotency_key

    t0 = datetime.now(timezone.utc) + timedelta(seconds=1)
    # Attempt 1 fails with 503 -> FAILED_RETRYING with 5s backoff
    transport = _RecordingTransport([LmsDeliveryResponse(status_code=503, error="HTTP 503: down")])
    assert (
        process_due_lms_deliveries(
            lambda: factory(),
            transport=transport,
            callback_url="https://lms.example.edu/cb",
            now=t0,
            base_backoff_seconds=5.0,
        )
        == 1
    )

    with factory() as db:
        row = db.get(LmsDeliveryOutbox, outbox_id)
        assert row is not None
        assert row.status == LmsDeliveryStatus.FAILED_RETRYING
        assert row.attempt_count == 1
        assert row.last_error == "HTTP 503: down"
        assert row.last_http_status == 503
        next_at = row.next_attempt_at
        if next_at.tzinfo is None:
            next_at = next_at.replace(tzinfo=timezone.utc)
        assert next_at >= t0 + timedelta(seconds=4)

    # Not due yet at t0 + 2s
    assert (
        process_due_lms_deliveries(
            lambda: factory(),
            transport=_RecordingTransport([]),
            callback_url="https://lms.example.edu/cb",
            now=t0 + timedelta(seconds=2),
        )
        == 0
    )

    # Attempt 2 fails at t0 + 6s -> DEAD_LETTER
    transport2 = _RecordingTransport([LmsDeliveryResponse(status_code=500, error="HTTP 500: boom")])
    assert (
        process_due_lms_deliveries(
            lambda: factory(),
            transport=transport2,
            callback_url="https://lms.example.edu/cb",
            now=t0 + timedelta(seconds=6),
            base_backoff_seconds=5.0,
        )
        == 1
    )

    lti = LtiSettings(
        tool_client_id="cid",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )
    orch = OrchestrationSettings(internal_terminate_token="t" * 40)
    app = FastAPI()
    app.include_router(
        build_orchestration_router(
            _OrchestrationDeps(
                settings=orch,
                lti_settings=lti,
                get_db=lambda: factory(),
                evidence_store=InMemoryEvidenceStore(),
            )
        )
    )
    client = TestClient(app)
    learner_tok = issue_session_token(
        ids["participant_id"], ids["session_id"], AppRole.LEARNER, settings=lti, now=ids["now"]
    )
    proctor_tok = issue_session_token(
        ids["admin_participant_id"], ids["session_id"], AppRole.PROCTOR, settings=lti, now=ids["now"]
    )

    # Learner sees status only — internal error details, attempt count, and
    # outbox UUID must NOT leak to learner tokens.
    learner_status = client.get(
        f"/sessions/{ids['session_id']}/status",
        headers={"Authorization": f"Bearer {learner_tok}"},
    )
    assert learner_status.status_code == 200
    l_body = learner_status.json()
    assert l_body["lms_delivery_status"] == "dead_letter"
    assert l_body["last_delivery_error"] is None
    assert l_body["lms_delivery_attempt_count"] == 0
    assert l_body["lms_delivery_outbox_id"] is None

    # Proctor sees full DEAD_LETTER diagnostics
    status_resp = client.get(
        f"/sessions/{ids['session_id']}/status",
        headers={"Authorization": f"Bearer {proctor_tok}"},
    )
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["lms_delivery_status"] == "dead_letter"
    assert body["last_delivery_error"] == "HTTP 500: boom"
    assert body["lms_delivery_attempt_count"] == 2
    assert body["lms_delivery_outbox_id"] == str(outbox_id)

    # Learner cannot call admin retry endpoint
    assert (
        client.post(
            f"/admin/lms-delivery/{outbox_id}/retry",
            headers={"Authorization": f"Bearer {learner_tok}"},
        ).status_code
        == 403
    )

    # Proctor lists outbox & triggers manual retry (preserves attempt_count, bumps max_attempts)
    list_resp = client.get(
        f"/admin/sessions/{ids['session_id']}/lms-delivery",
        headers={"Authorization": f"Bearer {proctor_tok}"},
    )
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    retry_resp = client.post(
        f"/admin/lms-delivery/{outbox_id}/retry",
        headers={"Authorization": f"Bearer {proctor_tok}"},
    )
    assert retry_resp.status_code == 200
    retried = retry_resp.json()
    assert retried["status"] == "pending"
    assert retried["attempt_count"] == 2
    assert retried["max_attempts"] == 3

    # Retry delivers with the exact same Idempotency-Key
    transport3 = _RecordingTransport([LmsDeliveryResponse(status_code=204)])
    assert (
        process_due_lms_deliveries(
            lambda: factory(),
            transport=transport3,
            callback_url="https://lms.example.edu/cb",
            now=datetime.now(timezone.utc) + timedelta(seconds=1),
        )
        == 1
    )
    assert transport3.calls[0][2] == idem_key

    # Retrying an already DELIVERED row returns 409
    delivered_retry = client.post(
        f"/admin/lms-delivery/{outbox_id}/retry",
        headers={"Authorization": f"Bearer {proctor_tok}"},
    )
    assert delivered_retry.status_code == 409
    assert delivered_retry.json()["detail"]["code"] == "lms_delivery_already_delivered"

    # Unknown session / outbox IDs return 404
    assert (
        client.get(
            f"/admin/sessions/{uuid.uuid4()}/lms-delivery",
            headers={"Authorization": f"Bearer {proctor_tok}"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/admin/lms-delivery/{uuid.uuid4()}/retry",
            headers={"Authorization": f"Bearer {proctor_tok}"},
        ).status_code
        == 404
    )


def test_worker_reaps_crashed_final_attempt_and_guards_stale_completion() -> None:
    _, factory = _make_db()
    ids = _seed(factory, status=SessionStatus.ACTIVE)
    now = datetime.now(timezone.utc)
    with factory() as db:
        sess = db.get(ExamSession, ids["session_id"])
        assert sess is not None
        apply_transition(sess, SessionStatus.TERMINATED, db=db, commit=True)
        outbox = db.execute(select(LmsDeliveryOutbox)).scalar_one()
        # Simulate worker crashed right after claiming final attempt (lease expired)
        outbox.status = LmsDeliveryStatus.FAILED_RETRYING
        outbox.attempt_count = 3
        outbox.max_attempts = 3
        outbox.next_attempt_at = now - timedelta(seconds=10)
        db.commit()
        outbox_id = outbox.id

    transport = _RecordingTransport([])
    claimed = process_due_lms_deliveries(
        lambda: factory(),
        transport=transport,
        callback_url="https://lms.example.edu/cb",
        now=now,
    )
    assert claimed == 0
    assert transport.calls == []
    with factory() as db:
        row = db.get(LmsDeliveryOutbox, outbox_id)
        assert row is not None
        assert row.status == LmsDeliveryStatus.DEAD_LETTER
        assert row.attempt_count == 3

    # Stale Phase-3 completion guard: bump attempt_count mid-send so the slow
    # first worker's failure does NOT overwrite the newer attempt.
    ids2 = _seed(factory, status=SessionStatus.ACTIVE)
    with factory() as db:
        sess2 = db.get(ExamSession, ids2["session_id"])
        assert sess2 is not None
        apply_transition(sess2, SessionStatus.TERMINATED, db=db, commit=True)
        outbox2 = db.execute(
            select(LmsDeliveryOutbox).where(
                LmsDeliveryOutbox.exam_session_id == ids2["session_id"]
            )
        ).scalar_one()
        outbox2_id = outbox2.id

    class _ConcurrentRetryTransport:
        def send(self, _url: str, *, payload: dict, idempotency_key: str) -> LmsDeliveryResponse:
            with factory() as db:
                r = db.get(LmsDeliveryOutbox, outbox2_id)
                assert r is not None
                r.attempt_count = 2
                r.last_error = "newer attempt error"
                db.commit()
            return LmsDeliveryResponse(status_code=503, error="stale error")

    process_due_lms_deliveries(
        lambda: factory(),
        transport=_ConcurrentRetryTransport(),
        callback_url="https://lms.example.edu/cb",
        now=now + timedelta(seconds=5),
    )
    with factory() as db:
        r2 = db.get(LmsDeliveryOutbox, outbox2_id)
        assert r2 is not None
        assert r2.attempt_count == 2
        assert r2.last_error == "newer attempt error"
        assert r2.status == LmsDeliveryStatus.PENDING
