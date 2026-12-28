"""Live PostgreSQL verification for retention deletion + immutability triggers."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from proctoring_engine.evidence import (
    InMemoryEvidenceStore,
    build_storage_key,
    run_retention_deletion,
)
from proctoring_engine.models import (
    DeliveryStatus,
    EvidenceArtifact,
    EvidenceKind,
    ExamSession,
    Flag,
    FlagSeverity,
    Participant,
    PolicyConfig,
    SessionStatus,
    TerminationDeliveryEvent,
    TerminationRecord,
)

pytestmark = pytest.mark.integration


def test_retention_deletes_expired_artifact_and_preserves_immutable_audit_rows(
    integration_engine: Engine,
) -> None:
    factory = sessionmaker(bind=integration_engine, autoflush=False, expire_on_commit=False)
    now = datetime.now(timezone.utc)
    store = InMemoryEvidenceStore()

    with factory() as db:
        p = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=f"pg-ret-{uuid.uuid4()}",
        )
        pol = PolicyConfig(name=f"pg-ret-pol-{uuid.uuid4()}", is_active=True)
        db.add_all([p, pol])
        db.flush()

        sess = ExamSession(
            participant_id=p.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-pg-ret",
            exam_reference="exam-pg-ret",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.TERMINATED,
            consent_recorded_at=now - timedelta(days=45),
            started_at=now - timedelta(days=45),
        )
        db.add(sess)
        db.flush()

        flag = Flag(
            exam_session_id=sess.id,
            policy_config_id=pol.id,
            severity=FlagSeverity.CRITICAL,
            rule_code="second_person",
            detail={"summary": "pg retention test"},
            confidence_lower=0.8,
            confidence_score=0.9,
            confidence_upper=0.99,
            triggered_termination=True,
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
        term_id = tr.id

        ev = TerminationDeliveryEvent(
            termination_record_id=tr.id,
            channel="client",
            status=DeliveryStatus.ACKNOWLEDGED,
        )
        db.add(ev)
        db.flush()
        ev_id = ev.id

        key = build_storage_key(sess.id, flag.id, "clip")
        store.upload(key, b"pg-video-bytes")
        art = EvidenceArtifact(
            flag_id=flag.id,
            kind=EvidenceKind.CLIP,
            storage_uri=f"s3://{key}",
            content_sha256="b" * 64,
            media_type="video/webm",
            byte_size=14,
            capture_started_at=now - timedelta(days=45),
            capture_ended_at=now - timedelta(days=45) + timedelta(seconds=10),
            retention_expires_at=now - timedelta(days=1),
        )
        db.add(art)
        db.commit()
        art_id = art.id

    with factory() as db:
        result = run_retention_deletion(db, store, now=now, batch_size=50)
        assert result.artifacts_deleted == 1
        assert result.storage_errors == 0
        assert result.row_errors == 0
        assert result.commit_failed is False

    with factory() as db:
        assert db.get(EvidenceArtifact, art_id) is None
        assert db.get(TerminationRecord, term_id) is not None
        assert db.get(TerminationDeliveryEvent, ev_id) is not None
        assert not store.exists(key)

        # Confirm PostgreSQL immutability trigger still blocks direct DELETE.
        with pytest.raises(DBAPIError, match="immutable"):
            db.execute(
                text("DELETE FROM termination_records WHERE id = :id"),
                {"id": term_id},
            )
        db.rollback()
        with pytest.raises(DBAPIError, match="immutable"):
            db.execute(
                text("DELETE FROM termination_delivery_events WHERE id = :id"),
                {"id": ev_id},
            )
        db.rollback()
