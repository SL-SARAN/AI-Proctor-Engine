"""PostgreSQL Integration Test for Migration 20261227_0005.

Verifies ``termination_delivery_events`` exists with its append-only
``termination_delivery_event_immutable`` trigger against live PostgreSQL.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError, ProgrammingError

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


def test_termination_delivery_events_migration_and_trigger_on_postgres() -> None:
    url = _get_integration_url()
    config = _get_alembic_config(url)

    _reset_database(url)
    command.upgrade(config, "head")

    engine = create_engine(url, pool_pre_ping=True, future=True)
    try:
        from sqlalchemy.orm import Session
        from proctoring_engine.models import (
            DeliveryStatus,
            ExamSession,
            Flag,
            FlagSeverity,
            Participant,
            PolicyConfig,
            SessionStatus,
            TerminationDeliveryEvent,
            TerminationRecord,
        )

        now = datetime.now(timezone.utc)
        with Session(engine) as db:
            p = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="s-1")
            pol = PolicyConfig(name="default", is_active=True)
            db.add_all([p, pol])
            db.flush()
            sess = ExamSession(
                participant_id=p.id,
                policy_config_id=pol.id,
                lti_issuer="https://lms.example.edu",
                lti_context_id="ctx-1",
                exam_reference="exam-1",
                attempt_reference="attempt-1",
                status=SessionStatus.TERMINATED,
                consent_recorded_at=now,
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
            db.flush()
            tr = TerminationRecord(
                exam_session_id=sess.id,
                triggering_flag_id=flag.id,
                reason="second_person",
            )
            db.add(tr)
            db.flush()
            ev = TerminationDeliveryEvent(
                id=uuid.uuid4(),
                termination_record_id=tr.id,
                channel="client",
                status=DeliveryStatus.SENT,
                occurred_at=now,
            )
            db.add(ev)
            db.commit()
            ev_id = ev.id
            tr_id = tr.id

        with engine.begin() as conn:
            with pytest.raises(ProgrammingError, match="termination delivery events are immutable"):
                with conn.begin_nested():
                    conn.execute(
                        text("UPDATE termination_delivery_events SET detail = 'x' WHERE id = :id"),
                        {"id": ev_id},
                    )
            with pytest.raises(ProgrammingError, match="termination delivery events are immutable"):
                with conn.begin_nested():
                    conn.execute(
                        text("DELETE FROM termination_delivery_events WHERE id = :id"),
                        {"id": ev_id},
                    )
            with pytest.raises(IntegrityError, match="ck_termination_delivery_event_channel"):
                with conn.begin_nested():
                    conn.execute(
                        text(
                            "INSERT INTO termination_delivery_events "
                            "(id, termination_record_id, channel, status, occurred_at) "
                            "VALUES (:id, :tr_id, 'bogus', 'sent', :now)"
                        ),
                        {"id": uuid.uuid4(), "tr_id": tr_id, "now": now},
                    )
            with pytest.raises(IntegrityError, match="ck_termination_delivery_event_answered_nonnegative"):
                with conn.begin_nested():
                    conn.execute(
                        text(
                            "INSERT INTO termination_delivery_events "
                            "(id, termination_record_id, channel, status, answered_questions, occurred_at) "
                            "VALUES (:id, :tr_id, 'client', 'acknowledged', -1, :now)"
                        ),
                        {"id": uuid.uuid4(), "tr_id": tr_id, "now": now},
                    )
    finally:
        engine.dispose()
