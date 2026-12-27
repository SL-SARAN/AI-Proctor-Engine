"""PostgreSQL concurrency tests for ``apply_transition`` row-level locking.

Verifies on real PostgreSQL (``INTEGRATION_DATABASE_URL``) that
``SELECT status FROM exam_sessions WHERE id = :id FOR UPDATE`` serializes
concurrent state transitions so only one writer wins and stale cached ORM
objects cannot overwrite a committed transition.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import datetime, timezone

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from proctoring_engine.models import (
    AdminRole,
    AdminUser,
    ExamSession,
    Flag,
    FlagSeverity,
    Participant,
    PolicyConfig,
    SessionStatus,
)
from proctoring_engine.orchestration._admin_service import record_proctor_review
from proctoring_engine.orchestration._state_machine import (
    InvalidSessionTransition,
    apply_transition,
)

# pyrefly: ignore [missing-import]
from tests.integration.conftest import _is_postgres, _reset_database


def _get_integration_url() -> str:
    url = os.environ.get("INTEGRATION_DATABASE_URL")
    if not url:
        pytest.skip("INTEGRATION_DATABASE_URL is not set")
    if not _is_postgres(url):
        pytest.skip("INTEGRATION_DATABASE_URL is not a PostgreSQL URL")
    return url


def _get_alembic_config(url: str) -> Config:
    os.environ["DATABASE_URL"] = url
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    config = Config(os.path.join(root, "alembic.ini"))
    config.set_main_option("script_location", os.path.join(root, "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    config.set_main_option("prepend_sys_path", f"{root}{os.pathsep}{root}/src")
    return config


def _seed_session(engine, *, status: SessionStatus = SessionStatus.ACTIVE):
    now = datetime.now(timezone.utc)
    with Session(engine) as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=f"s-{uuid.uuid4()}",
        )
        policy = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
        admin = AdminUser(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=f"proctor-{uuid.uuid4()}",
            role=AdminRole.PROCTOR,
        )
        db.add_all([participant, policy, admin])
        db.flush()
        sess = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=status,
            consent_recorded_at=now,
        )
        db.add(sess)
        db.flush()
        flag = Flag(
            exam_session_id=sess.id,
            policy_config_id=policy.id,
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
        return sess.id, flag.id, admin.id


def test_apply_transition_serializes_concurrent_terminations_on_postgres() -> None:
    """Two concurrent ACTIVE -> TERMINATED calls serialize on FOR UPDATE:
    exactly one succeeds and the second raises InvalidSessionTransition."""
    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_size=4, max_overflow=2, future=True)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        session_id, _, _ = _seed_session(engine, status=SessionStatus.ACTIVE)

        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        lock = threading.Lock()

        def worker() -> None:
            db = SessionLocal()
            try:
                sess = db.get(ExamSession, session_id)
                assert sess is not None and sess.status == SessionStatus.ACTIVE
                barrier.wait(timeout=5.0)
                apply_transition(sess, SessionStatus.TERMINATED, db=db)
                with lock:
                    outcomes.append("ok")
            except InvalidSessionTransition:
                db.rollback()
                with lock:
                    outcomes.append("rejected")
            finally:
                db.close()

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        assert sorted(outcomes) == ["ok", "rejected"]
        with SessionLocal() as check_db:
            assert check_db.get(ExamSession, session_id).status == SessionStatus.TERMINATED
    finally:
        engine.dispose()


def test_apply_transition_rejects_stale_orm_status_after_external_commit() -> None:
    """Even when a caller holds a stale ACTIVE ORM object in memory,
    apply_transition re-reads the locked DB row and rejects TERMINATED -> TERMINATED."""
    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_size=4, max_overflow=2, future=True)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        session_id, _, _ = _seed_session(engine, status=SessionStatus.ACTIVE)

        db_stale = SessionLocal()
        db_other = SessionLocal()
        try:
            stale_session = db_stale.get(ExamSession, session_id)
            assert stale_session is not None and stale_session.status == SessionStatus.ACTIVE

            other_session = db_other.get(ExamSession, session_id)
            assert other_session is not None
            apply_transition(other_session, SessionStatus.TERMINATED, db=db_other)

            # stale_session still believes status is ACTIVE in memory.
            assert stale_session.status == SessionStatus.ACTIVE
            with pytest.raises(InvalidSessionTransition):
                apply_transition(stale_session, SessionStatus.TERMINATED, db=db_stale)
        finally:
            db_stale.close()
            db_other.close()
    finally:
        engine.dispose()


def test_apply_transition_emits_update_even_when_stale_orm_matches_target() -> None:
    """Regression test: if in-memory ORM still has TERMINATED while DB moved to
    REINSTATED, apply_transition(..., TERMINATED) MUST still emit the UPDATE."""
    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_size=4, max_overflow=2, future=True)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        session_id, _, _ = _seed_session(engine, status=SessionStatus.TERMINATED)

        db_stale = SessionLocal()
        db_other = SessionLocal()
        try:
            stale_session = db_stale.get(ExamSession, session_id)
            assert stale_session is not None and stale_session.status == SessionStatus.TERMINATED

            other_session = db_other.get(ExamSession, session_id)
            assert other_session is not None
            apply_transition(other_session, SessionStatus.REINSTATED, db=db_other)

            # stale_session still holds TERMINATED in memory while DB is REINSTATED.
            assert stale_session.status == SessionStatus.TERMINATED
            apply_transition(stale_session, SessionStatus.TERMINATED, db=db_stale)

            with SessionLocal() as check_db:
                assert check_db.get(ExamSession, session_id).status == SessionStatus.TERMINATED
        finally:
            db_stale.close()
            db_other.close()
    finally:
        engine.dispose()


def test_concurrent_overturn_waits_for_row_lock_on_postgres() -> None:
    """record_proctor_review(overturned) blocks until a holder of FOR UPDATE commits
    TERMINATED, then sees TERMINATED and transitions cleanly to REINSTATED."""
    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_size=4, max_overflow=2, future=True)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        session_id, flag_id, admin_id = _seed_session(engine, status=SessionStatus.ACTIVE)

        lock_acquired = threading.Event()
        reviewer_started = threading.Event()
        holder_committed_at: list[float] = []
        reviewer_finished_at: list[float] = []
        errors: list[BaseException] = []
        result_status: list[SessionStatus] = []

        def holder() -> None:
            try:
                with SessionLocal() as db:
                    sess = db.execute(
                        select(ExamSession)
                        .where(ExamSession.id == session_id)
                        .with_for_update()
                    ).scalar_one()
                    lock_acquired.set()
                    assert reviewer_started.wait(timeout=5.0)
                    time.sleep(0.35)
                    sess.status = SessionStatus.TERMINATED
                    holder_committed_at.append(time.monotonic())
                    db.commit()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def reviewer() -> None:
            try:
                assert lock_acquired.wait(timeout=5.0)
                with SessionLocal() as db:
                    admin = db.get(AdminUser, admin_id)
                    reviewer_started.set()
                    res = record_proctor_review(
                        db,
                        flag_id=flag_id,
                        decision_value="overturned",
                        notes="concurrent overturn",
                        reviewer=admin,
                        now=datetime.now(timezone.utc),
                    )
                    reviewer_finished_at.append(time.monotonic())
                    result_status.append(res.session_status)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t_hold = threading.Thread(target=holder)
        t_rev = threading.Thread(target=reviewer)
        t_hold.start()
        t_rev.start()
        t_hold.join(timeout=10.0)
        t_rev.join(timeout=10.0)

        assert not t_hold.is_alive() and not t_rev.is_alive()
        assert errors == []
        assert len(holder_committed_at) == 1 and len(reviewer_finished_at) == 1
        assert reviewer_finished_at[0] >= holder_committed_at[0]
        assert result_status == [SessionStatus.REINSTATED]
        with SessionLocal() as check_db:
            assert check_db.get(ExamSession, session_id).status == SessionStatus.REINSTATED
    finally:
        engine.dispose()
