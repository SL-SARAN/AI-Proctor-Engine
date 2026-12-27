"""PostgreSQL test for SessionAggregator fallback rehydration from DB."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from proctoring_engine.fusion.aggregator import (
    PolicySnapshot,
    RULE_GAZE_AWAY_FREQUENCY,
    RULE_IDENTITY_CHECK_UNAVAILABLE,
    RULE_IDENTITY_MISMATCH,
    RULE_SECOND_PERSON,
    SessionAggregator,
    SessionContext,
)
from proctoring_engine.fusion.state_store import rehydrate_snapshot_from_db
from proctoring_engine.models import (
    ExamSession,
    Flag,
    FlagSeverity,
    Participant,
    PolicyConfig,
    ProctorReview,
    ReviewDecision,
    SessionStatus,
    TelemetryEvent,
    TelemetryModality,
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


def test_rehydrate_snapshot_from_postgres() -> None:
    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_pre_ping=True)
    try:
        now_dt = datetime.now(timezone.utc)
        now_ms = int(now_dt.timestamp() * 1000)
        with Session(engine) as db:
            participant = Participant(
                lti_issuer="https://lms.example.edu",
                lms_user_reference=f"pg-rehyd-{uuid.uuid4()}",
            )
            policy_row = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
            db.add_all([participant, policy_row])
            db.flush()
            session = ExamSession(
                participant_id=participant.id,
                policy_config_id=policy_row.id,
                lti_issuer="https://lms.example.edu",
                lti_context_id="ctx-1",
                exam_reference="exam-1",
                attempt_reference=str(uuid.uuid4()),
                status=SessionStatus.ACTIVE,
                consent_recorded_at=now_dt,
                started_at=now_dt,
                accumulated_medium_score=4.5,
            )
            db.add(session)
            db.flush()
            db.add_all(
                [
                    TelemetryEvent(
                        exam_session_id=session.id,
                        modality=TelemetryModality.GAZE,
                        event_type="off_screen",
                        occurred_at=now_dt - timedelta(seconds=25),
                        received_at=now_dt - timedelta(seconds=25),
                        confidence=0.85,
                    ),
                    Flag(
                        exam_session_id=session.id,
                        policy_config_id=policy_row.id,
                        rule_code=RULE_GAZE_AWAY_FREQUENCY,
                        severity=FlagSeverity.MEDIUM,
                        confidence_score=0.85,
                        confidence_lower=0.85,
                        confidence_upper=0.85,
                        detail={"gaze_away_count": 3},
                        created_at=now_dt - timedelta(seconds=20),
                    ),
                    Flag(
                        exam_session_id=session.id,
                        policy_config_id=policy_row.id,
                        rule_code=RULE_SECOND_PERSON,
                        severity=FlagSeverity.CRITICAL,
                        confidence_score=0.95,
                        confidence_lower=0.9,
                        confidence_upper=0.99,
                        triggered_termination=True,
                        detail={"face_count": 2},
                        created_at=now_dt - timedelta(seconds=10),
                    ),
                    Flag(
                        exam_session_id=session.id,
                        policy_config_id=policy_row.id,
                        rule_code=RULE_IDENTITY_CHECK_UNAVAILABLE,
                        severity=FlagSeverity.MEDIUM,
                        confidence_score=1.0,
                        confidence_lower=1.0,
                        confidence_upper=1.0,
                        detail={},
                        created_at=now_dt - timedelta(seconds=100),
                    ),
                ]
            )
            db.commit()
            session_id = session.id

        with Session(engine) as db:
            loaded = db.get(ExamSession, session_id)
            assert loaded is not None
            policy = PolicySnapshot(gaze_window_seconds=300)
            snap = rehydrate_snapshot_from_db(
                db,
                loaded,
                policy=policy,
                now_ms=now_ms,
            )

        assert snap["accumulated_score"] == 4.5
        assert snap["second_person_fired"] is True
        assert snap["identity_unavailable_fired"] is True
        assert len(snap["gaze_away_events"]) == 3
        # Ensure chronological ordering and SessionAggregator.from_snapshot() acceptance
        ended = [e["ended_at_ms"] for e in snap["gaze_away_events"]]
        assert ended == sorted(ended)

        agg = SessionAggregator(
            policy=policy,
            context=SessionContext(
                exam_session_id=session_id,
                participant_id=uuid.uuid4(),
                exam_reference="exam-1",
                policy_config_id=uuid.uuid4(),
            ),
        )
        agg.from_snapshot(snap)
        assert agg.accumulated_score == 4.5
        assert agg.second_person_fired is True
        assert agg.identity_unavailable_fired is True
        assert agg.gaze_away_count_in_window == 3

        # Overturning the second_person flag scopes out pre-reinstate termination
        # flags and gaze_away_events while preserving accumulated_score and
        # identity_unavailable_fired.
        with Session(engine) as db:
            from sqlalchemy import select

            sp_flag = db.execute(
                select(Flag).where(
                    Flag.exam_session_id == session_id,
                    Flag.rule_code == RULE_SECOND_PERSON,
                )
            ).scalar_one()
            review = ProctorReview(
                flag_id=sp_flag.id,
                reviewer_reference="proctor-1",
                decision=ReviewDecision.OVERTURNED,
                created_at=now_dt - timedelta(seconds=5),
            )
            db.add(review)
            db.flush()
            loaded = db.get(ExamSession, session_id)
            assert loaded is not None
            snap_after = rehydrate_snapshot_from_db(
                db, loaded, policy=policy, now_ms=now_ms
            )
            assert snap_after["second_person_fired"] is False
            assert snap_after["gaze_away_events"] == []
            assert snap_after["accumulated_score"] == 4.5
            assert snap_after["identity_unavailable_fired"] is True
            assert snap_after["last_reinstate_id"] == str(review.id)
    finally:
        engine.dispose()
