"""Tests for atomic automatic termination (Step 4, Part B-2).

Exercises the real FastAPI WebSocket + orchestration routers against an
in-memory SQLite database with ``StaticPool`` and ``PRAGMA foreign_keys=ON``:

1. ``test_auto_termination_sets_status_terminated_and_enables_reinstate`` —
   confirms that an automatic kill-switch commits the ``Flag``,
   ``TerminationRecord``, and ``ExamSession.status = TERMINATED`` transition
   together in one transaction, so reconnecting closes with 4003 and an
   ``overturned`` proctor review returns ``session_status: "reinstated"``.
2. ``test_frames_after_kill_switch_ignored_and_closed_on_ack`` —
   confirms post-kill-switch telemetry frames are silently ignored, a matching
   ``kill_switch_ack`` is acked and closes with 4003, and immutable
   ``TerminationDeliveryEvent`` rows record ``SENT`` and ``ACKNOWLEDGED``.
3. ``test_kill_switch_closes_after_grace_timeout_without_ack`` —
   confirms the server closes with 4003 when no ``kill_switch_ack`` arrives
   before the grace timeout.
4. ``test_non_matching_kill_switch_ack_does_not_cancel_grace_or_close`` —
   confirms a bogus/stale ``flag_id`` in ``kill_switch_ack`` leaves the grace
   timer active so the real ack can still arrive and record ``ACKNOWLEDGED``.
5. ``test_rejected_transition_keeps_flag_without_error_count_bump`` —
   confirms that when a termination-triggering decision lands on a session
   already in ``TERMINATED`` or ``UNDER_REVIEW``, the flag is kept, no
   exception is raised, ``error_count`` stays 0, and a warning is logged.
6. ``test_reinstated_session_reterminates_with_append_only_history`` —
   confirms ``ACTIVE -> TERMINATED -> REINSTATED -> TERMINATED`` appends a
   second ``TerminationRecord`` without touching the first.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.websockets import WebSocketDisconnect

from proctoring_engine.evidence._s3 import InMemoryEvidenceStore
from proctoring_engine.fusion._types import FlagDecision
from proctoring_engine.inference._types import ConfidenceInterval
from proctoring_engine.lti import LtiSettings, issue_session_token
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.models import (
    AdminRole,
    AdminUser,
    Base,
    DeliveryStatus,
    ExamSession,
    Flag,
    ImmutableRecordError,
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
from proctoring_engine.orchestration._flag_persistence_worker import (
    FlagPersistenceWorker,
)
from proctoring_engine.orchestration._frame_dispatcher import PersistedFlag
from proctoring_engine.orchestration._routes import _OrchestrationDeps
from proctoring_engine.websocket import TelemetryEventBuffer, build_ws_router
from proctoring_engine.websocket.client import TelemetryLight
from proctoring_engine.websocket.routes import _WsRouterDeps
from proctoring_engine.websocket.server import BufferedEvent


PERSIST_DEADLINE_SECONDS = 5.0


def _env_light(session_id: str, face_count: int = 2) -> dict[str, Any]:
    return {
        "type": "telemetry_light",
        "session_id": session_id,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "payload": {
            "modality": "face_presence",
            "face_count": face_count,
            "confidence": 0.95,
            "bbox": [0.1, 0.2, 0.3, 0.4],
        },
    }


def _wait_for_flags(db: Session, session_id: uuid.UUID, min_count: int = 1) -> list[Flag]:
    deadline = time.monotonic() + PERSIST_DEADLINE_SECONDS
    while time.monotonic() < deadline:
        db.expire_all()
        rows = (
            db.query(Flag)
            .filter_by(exam_session_id=session_id)
            .order_by(Flag.created_at)
            .all()
        )
        if len(rows) >= min_count:
            return rows
        time.sleep(0.05)
    db.expire_all()
    return (
        db.query(Flag)
        .filter_by(exam_session_id=session_id)
        .order_by(Flag.created_at)
        .all()
    )


def _build_env(*, kill_switch_close_grace_seconds: float = 5.0):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn: object, _: object) -> None:
        cursor = dbapi_conn.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    db = SessionLocal()

    policy = PolicyConfig(name="cs101", is_active=True)
    participant = Participant(
        lti_issuer="https://lms.example.edu",
        lms_user_reference="student-1",
    )
    proctor_participant = Participant(
        lti_issuer="https://lms.example.edu",
        lms_user_reference="proctor-1",
    )
    proctor = AdminUser(
        lti_issuer="https://lms.example.edu",
        lms_user_reference="proctor-1",
        role=AdminRole.PROCTOR,
    )
    db.add_all([policy, participant, proctor_participant, proctor])
    db.flush()

    exam_session = ExamSession(
        participant_id=participant.id,
        lti_issuer="https://lms.example.edu",
        lti_context_id="ctx-1",
        exam_reference="exam-1",
        attempt_reference="attempt-1",
        policy_config_id=policy.id,
        status=SessionStatus.PENDING,
        consent_recorded_at=datetime.now(timezone.utc),
    )
    db.add(exam_session)
    db.commit()

    lti_settings = LtiSettings(
        tool_client_id="tool",
        launch_url="http://localhost/lti/launch",
        session_token_secret="x" * 32,
    )
    orch_settings = OrchestrationSettings(
        internal_terminate_token="t" * 32,
        retention_default_seconds=86400,
    )
    learner_token = issue_session_token(
        participant.id,
        exam_session.id,
        AppRole.LEARNER,
        settings=lti_settings,
    )
    proctor_token = issue_session_token(
        proctor_participant.id,
        exam_session.id,
        AppRole.PROCTOR,
        settings=lti_settings,
    )

    app = FastAPI()
    app.include_router(
        build_ws_router(
            _WsRouterDeps(
                settings=lti_settings,
                get_db=lambda: SessionLocal(),
                event_buffer=TelemetryEventBuffer(maxlen=128),
                heartbeat_interval_seconds=300,
                heartbeat_timeout_seconds=300,
                kill_switch_close_grace_seconds=kill_switch_close_grace_seconds,
            )
        )
    )
    app.include_router(
        build_orchestration_router(
            _OrchestrationDeps(
                settings=orch_settings,
                lti_settings=lti_settings,
                get_db=lambda: SessionLocal(),
                evidence_store=InMemoryEvidenceStore(),
            )
        )
    )
    return engine, SessionLocal, db, exam_session, learner_token, proctor_token, TestClient(app)


def test_auto_termination_sets_status_terminated_and_enables_reinstate() -> None:
    """Automatic kill-switch moves ExamSession.status to TERMINATED atomically,
    so reconnect is rejected with 4003 and overturned review reinstates it."""
    engine, _SessionLocal, db, exam_session, learner_token, proctor_token, client = _build_env()
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        with client.websocket_connect("/ws", subprotocols=sub) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["payload"]["status"] == "active"

            for _ in range(3):
                ws.send_json(_env_light(str(exam_session.id), face_count=2))
                ack = ws.receive_json()
                assert ack["type"] == "ack"

            flags = _wait_for_flags(db, exam_session.id, min_count=1)
            assert len(flags) == 1
            first_flag_id = str(flags[0].id)

            ks = ws.receive_json()
            assert ks["type"] == "kill_switch"
            assert ks["payload"]["reason"] == "second_person"
            assert ks["payload"]["flag_id"] == first_flag_id

        # Status must now be TERMINATED, with 1 TerminationRecord linked to first flag.
        db.expire_all()
        reloaded = db.get(ExamSession, exam_session.id)
        assert reloaded is not None
        assert reloaded.status == SessionStatus.TERMINATED

        terms = db.query(TerminationRecord).filter_by(exam_session_id=exam_session.id).all()
        assert len(terms) == 1
        assert str(terms[0].triggering_flag_id) == first_flag_id
        assert terms[0].reason == "second_person"

        # Reconnecting with the same token must close with 4003.
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws", subprotocols=sub) as ws2:
                ws2.receive_json()
        assert exc_info.value.code == 4003
        assert exc_info.value.reason == "Session not found or in terminal state."

        # Overturning the triggering flag must return session_status: reinstated.
        resp = client.post(
            f"/admin/flags/{first_flag_id}/review",
            headers={"Authorization": f"Bearer {proctor_token}"},
            json={"decision": "overturned", "notes": "false positive"},
        )
        assert resp.status_code == 201
        assert resp.json()["session_status"] == "reinstated"

        db.expire_all()
        after_review = db.get(ExamSession, exam_session.id)
        assert after_review is not None
        assert after_review.status == SessionStatus.REINSTATED
    finally:
        db.close()
        engine.dispose()


def test_frames_after_kill_switch_ignored_and_closed_on_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After kill_switch is delivered:
    - subsequent telemetry frames are ignored (never buffered or acked);
    - kill_switch_ack is acked and then the server closes the socket with 4003.
    """
    workers_seen: list[FlagPersistenceWorker] = []
    orig_start = FlagPersistenceWorker.start

    def _track_start(self: FlagPersistenceWorker) -> None:
        workers_seen.append(self)
        orig_start(self)

    monkeypatch.setattr(FlagPersistenceWorker, "start", _track_start)

    engine, _SessionLocal, db, exam_session, learner_token, _proctor_token, client = _build_env()
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        with client.websocket_connect("/ws", subprotocols=sub) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            for _ in range(3):
                ws.send_json(_env_light(str(exam_session.id), face_count=2))
                assert ws.receive_json()["type"] == "ack"

            flags = _wait_for_flags(db, exam_session.id, min_count=1)
            flag_id = str(flags[0].id)
            ks = ws.receive_json()
            assert ks["type"] == "kill_switch"

            # Frames sent after kill_switch must be silently ignored (no ack).
            for _ in range(3):
                ws.send_json(_env_light(str(exam_session.id), face_count=2))

            # Sending kill_switch_ack returns the ack for the ack (seq 3, proving
            # the 3 ignored frames were not acked or buffered) and closes with 4003.
            ws.send_json(
                {
                    "type": "kill_switch_ack",
                    "session_id": str(exam_session.id),
                    "captured_at": datetime.now(timezone.utc).isoformat(),
                    "payload": {"flag_id": flag_id, "answered_questions": 10},
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "ack"
            assert ack["payload"]["seq"] == 3

            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 4003
            assert exc_info.value.reason == "Session terminated."

        time.sleep(0.2)
        db.expire_all()
        assert len(db.query(Flag).filter_by(exam_session_id=exam_session.id).all()) == 1
        terms = db.query(TerminationRecord).filter_by(exam_session_id=exam_session.id).all()
        assert len(terms) == 1
        assert workers_seen[-1].error_count == 0
        assert db.get(ExamSession, exam_session.id).status == SessionStatus.TERMINATED

        # Append-only delivery events record SENT and ACKNOWLEDGED without
        # mutating the immutable TerminationRecord row.
        events = (
            db.query(TerminationDeliveryEvent)
            .filter_by(termination_record_id=terms[0].id)
            .order_by(TerminationDeliveryEvent.occurred_at)
            .all()
        )
        assert [(e.channel, e.status) for e in events] == [
            ("client", DeliveryStatus.SENT),
            ("client", DeliveryStatus.ACKNOWLEDGED),
        ]
        assert events[1].answered_questions == 10

        # Delivery events themselves are immutable at the ORM layer.
        events[0].detail = "tampered"
        with pytest.raises(ImmutableRecordError, match="termination delivery events are immutable"):
            db.commit()
        db.rollback()
    finally:
        db.close()
        engine.dispose()


def test_kill_switch_closes_after_grace_timeout_without_ack() -> None:
    """If the client never sends kill_switch_ack, the server closes after grace timeout."""
    engine, _SessionLocal, db, exam_session, learner_token, _proctor_token, client = _build_env(
        kill_switch_close_grace_seconds=0.15,
    )
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        with client.websocket_connect("/ws", subprotocols=sub) as ws:
            assert ws.receive_json()["type"] == "session_ready"

            for _ in range(3):
                ws.send_json(_env_light(str(exam_session.id), face_count=2))
                assert ws.receive_json()["type"] == "ack"

            ks = ws.receive_json()
            assert ks["type"] == "kill_switch"

            # Do NOT send kill_switch_ack; wait for server-initiated close.
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 4003
            assert exc_info.value.reason == "Session terminated."
    finally:
        db.close()
        engine.dispose()


def test_rejected_transition_keeps_flag_without_error_count_bump(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When a termination-triggering decision lands on TERMINATED or UNDER_REVIEW,
    the flag is kept, no exception escapes, error_count stays 0, and a warning is logged."""
    for initial_status in (SessionStatus.TERMINATED, SessionStatus.UNDER_REVIEW):
        engine, SessionLocal, db, exam_session, _learner_token, _proctor_token, _client = _build_env()
        try:
            exam_session.status = initial_status
            db.commit()

            eid = uuid.uuid4()
            msg = TelemetryLight(
                session_id=str(exam_session.id),
                captured_at=datetime.now(timezone.utc),
                payload={"face_count": 2, "confidence": 0.95, "bbox": [0.1, 0.2, 0.3, 0.4]},
            )
            ev = BufferedEvent(message=msg, received_at=datetime.now(timezone.utc), seq=0)
            ev.synthetic_id = eid

            decision = FlagDecision(
                rule_code="second_person",
                severity="critical",
                confidence=ConfidenceInterval(0.9, 0.95, 0.99),
                contributing_event_ids=(eid,),
                triggered_termination=True,
            )
            item = PersistedFlag(decision=decision, contributing_events=(ev,))

            import queue as _queue
            from unittest.mock import MagicMock

            dispatcher = MagicMock()
            dispatcher._config.context.exam_session_id = exam_session.id
            dispatcher.flag_decisions = _queue.Queue()
            dispatcher.flag_decisions.put(item)

            ks_calls: list[tuple[str, str]] = []
            worker = FlagPersistenceWorker(
                dispatcher=dispatcher,
                get_db=lambda: SessionLocal(),
                on_kill_switch=lambda fid, reason: ks_calls.append((fid, reason)),
            )

            with caplog.at_level(logging.WARNING):
                caplog.clear()
                worker.start()
                deadline = time.monotonic() + 2.0
                while worker.persisted_count < 1 and worker.error_count < 1 and time.monotonic() < deadline:
                    time.sleep(0.02)
                worker.stop()

            assert worker.error_count == 0
            assert worker.persisted_count == 1
            assert ks_calls == []
            assert any(
                rec.levelno == logging.WARNING
                and "cannot transition session" in rec.getMessage()
                and str(exam_session.id) in rec.getMessage()
                for rec in caplog.records
            )

            db.expire_all()
            reloaded = db.get(ExamSession, exam_session.id)
            assert reloaded is not None
            assert reloaded.status == initial_status
            assert len(db.query(Flag).filter_by(exam_session_id=exam_session.id).all()) == 1
            assert len(db.query(TerminationRecord).filter_by(exam_session_id=exam_session.id).all()) == 0
        finally:
            db.close()
            engine.dispose()


def test_non_matching_kill_switch_ack_does_not_cancel_grace_or_close() -> None:
    """A stale/wrong flag_id in kill_switch_ack must NOT cancel the grace timer
    or close the socket prematurely; the real ack can still arrive and record
    DeliveryStatus.ACKNOWLEDGED."""
    engine, _SessionLocal, db, exam_session, learner_token, _proctor_token, client = _build_env(
        kill_switch_close_grace_seconds=0.5,
    )
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        with client.websocket_connect("/ws", subprotocols=sub) as ws:
            assert ws.receive_json()["type"] == "session_ready"

            for _ in range(3):
                ws.send_json(_env_light(str(exam_session.id), face_count=2))
                assert ws.receive_json()["type"] == "ack"

            flags = _wait_for_flags(db, exam_session.id, min_count=1)
            real_flag_id = str(flags[0].id)
            ks = ws.receive_json()
            assert ks["type"] == "kill_switch"
            assert ks["payload"]["flag_id"] == real_flag_id

            # Bogus flag_id: acked, but must NOT close or cancel grace timer.
            ws.send_json(
                {
                    "type": "kill_switch_ack",
                    "session_id": str(exam_session.id),
                    "captured_at": datetime.now(timezone.utc).isoformat(),
                    "payload": {"flag_id": "wrong-id", "answered_questions": 1},
                }
            )
            bogus_ack = ws.receive_json()
            assert bogus_ack["type"] == "ack"
            assert bogus_ack["payload"]["seq"] == 3

            # Real flag_id arrives afterwards: records ACKNOWLEDGED and closes 4003.
            ws.send_json(
                {
                    "type": "kill_switch_ack",
                    "session_id": str(exam_session.id),
                    "captured_at": datetime.now(timezone.utc).isoformat(),
                    "payload": {"flag_id": real_flag_id, "answered_questions": 7},
                }
            )
            real_ack = ws.receive_json()
            assert real_ack["type"] == "ack"
            assert real_ack["payload"]["seq"] == 4

            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 4003
            assert exc_info.value.reason == "Session terminated."

        db.expire_all()
        terms = db.query(TerminationRecord).filter_by(exam_session_id=exam_session.id).all()
        assert len(terms) == 1
        events = (
            db.query(TerminationDeliveryEvent)
            .filter_by(termination_record_id=terms[0].id)
            .order_by(TerminationDeliveryEvent.occurred_at)
            .all()
        )
        assert [(e.channel, e.status) for e in events] == [
            ("client", DeliveryStatus.SENT),
            ("client", DeliveryStatus.ACKNOWLEDGED),
        ]
        assert events[1].answered_questions == 7
    finally:
        db.close()
        engine.dispose()


def test_reinstated_session_reterminates_with_append_only_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full append-only re-termination cycle:
    ACTIVE -> TERMINATED (term1, flag1) -> REINSTATED (overturned) ->
    reconnect -> TERMINATED (term2, flag2), keeping term1 untouched."""
    workers_seen: list[FlagPersistenceWorker] = []
    orig_start = FlagPersistenceWorker.start

    def _track_start(self: FlagPersistenceWorker) -> None:
        workers_seen.append(self)
        orig_start(self)

    monkeypatch.setattr(FlagPersistenceWorker, "start", _track_start)

    engine, _SessionLocal, db, exam_session, learner_token, proctor_token, client = _build_env()
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        # 1. First termination.
        with client.websocket_connect("/ws", subprotocols=sub) as ws1:
            ready1 = ws1.receive_json()
            assert ready1["type"] == "session_ready"
            assert ready1["payload"]["status"] == "active"

            for _ in range(3):
                ws1.send_json(_env_light(str(exam_session.id), face_count=2))
                assert ws1.receive_json()["type"] == "ack"

            flags1 = _wait_for_flags(db, exam_session.id, min_count=1)
            assert len(flags1) == 1
            flag1_id = flags1[0].id

            ks1 = ws1.receive_json()
            assert ks1["type"] == "kill_switch"
            assert ks1["payload"]["flag_id"] == str(flag1_id)

        db.expire_all()
        assert db.get(ExamSession, exam_session.id).status == SessionStatus.TERMINATED
        terms1 = (
            db.query(TerminationRecord)
            .filter_by(exam_session_id=exam_session.id)
            .all()
        )
        assert len(terms1) == 1
        term1_id = terms1[0].id
        assert terms1[0].triggering_flag_id == flag1_id

        # 2. Proctor overturns flag1 -> REINSTATED.
        resp = client.post(
            f"/admin/flags/{flag1_id}/review",
            headers={"Authorization": f"Bearer {proctor_token}"},
            json={"decision": "overturned", "notes": "first flag overturned"},
        )
        assert resp.status_code == 201
        assert resp.json()["session_status"] == "reinstated"

        # 3. Reconnect while REINSTATED and trigger a second termination.
        with client.websocket_connect("/ws", subprotocols=sub) as ws2:
            ready2 = ws2.receive_json()
            assert ready2["type"] == "session_ready"
            assert ready2["payload"]["status"] == "reinstated"

            for _ in range(3):
                ws2.send_json(_env_light(str(exam_session.id), face_count=2))
                assert ws2.receive_json()["type"] == "ack"

            flags2 = _wait_for_flags(db, exam_session.id, min_count=2)
            assert len(flags2) == 2
            flag2_id = [f.id for f in flags2 if f.id != flag1_id][0]

            ks2 = ws2.receive_json()
            assert ks2["type"] == "kill_switch"
            assert ks2["payload"]["reason"] == "second_person"
            assert ks2["payload"]["flag_id"] == str(flag2_id)

        # 4. Assert append-only history, untouched term1, zero worker errors, and 4003 on reconnect.
        assert all(w.error_count == 0 for w in workers_seen)

        db.expire_all()
        reloaded = db.get(ExamSession, exam_session.id)
        assert reloaded is not None
        assert reloaded.status == SessionStatus.TERMINATED
        assert len(reloaded.termination_records) == 2

        terms2 = (
            db.query(TerminationRecord)
            .filter_by(exam_session_id=exam_session.id)
            .all()
        )
        assert len(terms2) == 2
        by_id = {t.id: t for t in terms2}
        assert term1_id in by_id
        assert by_id[term1_id].triggering_flag_id == flag1_id
        second_terms = [t for t in terms2 if t.id != term1_id]
        assert len(second_terms) == 1
        assert second_terms[0].triggering_flag_id == flag2_id
        assert second_terms[0].reason == "second_person"

        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws", subprotocols=sub) as ws3:
                ws3.receive_json()
        assert exc_info.value.code == 4003
        assert exc_info.value.reason == "Session not found or in terminal state."
    finally:
        db.close()
        engine.dispose()
