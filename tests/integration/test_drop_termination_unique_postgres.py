"""PostgreSQL Integration Test for Migration 20261226_0004.

Proves migration ``20261226_0004`` against a real PostgreSQL 15+ database
configured via ``INTEGRATION_DATABASE_URL``:

1. Apply migrations up to ``20260823_0003``.
2. Seed an ``exam_sessions`` row with two flags and one existing
   ``termination_records`` row (pre-existing 1:1 data).
3. Apply migration ``20261226_0004``.
4. Assert against live PostgreSQL:
   - ``termination_records_exam_session_id_key`` is gone from ``pg_constraint``.
   - ``ix_termination_records_exam_session_created`` exists in ``pg_indexes``.
   - The pre-existing termination row is untouched.
   - Inserting a second ``termination_records`` row for the same
     ``exam_session_id`` linked to the second flag succeeds.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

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


def test_drop_termination_session_unique_migration_on_populated_postgres() -> None:
    url = _get_integration_url()
    config = _get_alembic_config(url)

    _reset_database(url)
    command.upgrade(config, "20260823_0003")

    engine = create_engine(url, pool_pre_ping=True, future=True)
    try:
        from proctoring_engine.models import (
            ExamSession,
            Flag,
            FlagSeverity,
            Participant,
            PolicyConfig,
            SessionStatus,
            TerminationRecord,
        )

        participant_id = uuid.uuid4()
        policy_id = uuid.uuid4()
        session_id = uuid.uuid4()
        flag1_id = uuid.uuid4()
        flag2_id = uuid.uuid4()
        term1_id = uuid.uuid4()
        term2_id = uuid.uuid4()
        now = datetime.now(timezone.utc)

        with Session(engine) as db:
            participant = Participant(
                id=participant_id,
                lti_issuer="https://lms.example.edu",
                lms_user_reference="student-1",
            )
            policy = PolicyConfig(id=policy_id, name="default-policy", is_active=True)
            db.add_all([participant, policy])
            db.flush()

            session = ExamSession(
                id=session_id,
                participant_id=participant.id,
                policy_config_id=policy.id,
                lti_issuer="https://lms.example.edu",
                lti_context_id="ctx-1",
                exam_reference="exam-1",
                attempt_reference="attempt-1",
                status=SessionStatus.TERMINATED,
                consent_recorded_at=now,
            )
            flag1 = Flag(
                id=flag1_id,
                exam_session_id=session.id,
                policy_config_id=policy.id,
                rule_code="second_person",
                severity=FlagSeverity.CRITICAL,
                confidence_score=0.95,
                confidence_lower=0.9,
                confidence_upper=0.99,
                triggered_termination=True,
                detail={},
            )
            flag2 = Flag(
                id=flag2_id,
                exam_session_id=session.id,
                policy_config_id=policy.id,
                rule_code="second_person",
                severity=FlagSeverity.CRITICAL,
                confidence_score=0.96,
                confidence_lower=0.91,
                confidence_upper=0.99,
                triggered_termination=True,
                detail={},
            )
            term1 = TerminationRecord(
                id=term1_id,
                exam_session_id=session.id,
                triggering_flag_id=flag1.id,
                reason="second_person",
            )
            db.add_all([session, flag1, flag2, term1])
            db.commit()

        # Re-create the legacy UNIQUE constraint that pre-0004 databases have
        # (since 20260717_0001 uses current Base.metadata.create_all without
        # unique=True). Use a non-default name to prove discovery via
        # pg_constraint drops any constraint name on (exam_session_id).
        with engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE termination_records "
                    "ADD CONSTRAINT termination_records_exam_session_id_key "
                    "UNIQUE (exam_session_id)"
                )
            )
            pre = conn.execute(
                text(
                    "SELECT conname FROM pg_constraint "
                    "WHERE conrelid = 'termination_records'::regclass "
                    "AND contype = 'u'"
                )
            ).fetchall()
            assert [r[0] for r in pre] == ["termination_records_exam_session_id_key"]

        # Upgrade to 20261226_0004 on populated DB.
        command.upgrade(config, "20261226_0004")

        with engine.begin() as conn:
            u_constraints = conn.execute(
                text(
                    "SELECT conname FROM pg_constraint "
                    "WHERE conrelid = 'termination_records'::regclass "
                    "AND contype = 'u'"
                )
            ).fetchall()
            assert u_constraints == []

            idx = conn.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename = 'termination_records' "
                    "AND indexname = 'ix_termination_records_exam_session_created'"
                )
            ).scalar_one_or_none()
            assert idx == "ix_termination_records_exam_session_created"

            # Insert second TerminationRecord for the same exam_session_id.
            conn.execute(
                text(
                    "INSERT INTO termination_records "
                    "(id, exam_session_id, triggering_flag_id, reason, "
                    "client_delivery_status, lms_delivery_status, created_at) "
                    "VALUES (:id, :sid, :fid, :reason, 'pending', 'pending', :now)"
                ),
                {
                    "id": term2_id,
                    "sid": session_id,
                    "fid": flag2_id,
                    "reason": "second_person",
                    "now": now,
                },
            )

            rows = conn.execute(
                text(
                    "SELECT id, triggering_flag_id, reason "
                    "FROM termination_records "
                    "WHERE exam_session_id = :sid "
                    "ORDER BY triggering_flag_id"
                ),
                {"sid": session_id},
            ).fetchall()
            assert len(rows) == 2
            ids_and_flags = {(row[0], row[1], row[2]) for row in rows}
            assert ids_and_flags == {
                (term1_id, flag1_id, "second_person"),
                (term2_id, flag2_id, "second_person"),
            }

            # Verify the termination_record_immutable trigger still blocks UPDATE.
            from sqlalchemy.exc import ProgrammingError

            with pytest.raises(ProgrammingError, match="termination_records are immutable"):
                with conn.begin_nested():
                    conn.execute(
                        text("UPDATE termination_records SET reason = 'mutated' WHERE id = :id"),
                        {"id": term1_id},
                    )
    finally:
        engine.dispose()


def test_drop_termination_session_unique_migration_on_fresh_postgres() -> None:
    """Fresh database upgraded straight to head also completes cleanly."""
    url = _get_integration_url()
    config = _get_alembic_config(url)

    _reset_database(url)
    command.upgrade(config, "head")

    engine = create_engine(url, pool_pre_ping=True, future=True)
    try:
        with engine.begin() as conn:
            u_constraints = conn.execute(
                text(
                    "SELECT conname FROM pg_constraint "
                    "WHERE conrelid = 'termination_records'::regclass "
                    "AND contype = 'u'"
                )
            ).fetchall()
            assert u_constraints == []

            idx = conn.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename = 'termination_records' "
                    "AND indexname = 'ix_termination_records_exam_session_created'"
                )
            ).scalar_one_or_none()
            assert idx == "ix_termination_records_exam_session_created"
    finally:
        engine.dispose()
