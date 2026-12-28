"""Tests for the retention deletion CLI and hardened batching semantics."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from proctoring_engine.config import Settings
from proctoring_engine.evidence import (
    EvidenceNotFoundError,
    InMemoryEvidenceStore,
    S3EvidenceStore,
    build_storage_key,
    run_retention_deletion,
)
from proctoring_engine.models import (
    Base,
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
from proctoring_engine.retention import run_retention_job


def _make_sqlite_file_db(tmp_path: Path):
    db_path = tmp_path / "retention.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    return db_path, engine, sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _seed_expired_artifact(
    db,
    store: InMemoryEvidenceStore | None,
    *,
    now: datetime,
    expired: bool = True,
    with_termination: bool = False,
) -> tuple[uuid.UUID, str, uuid.UUID | None, uuid.UUID | None]:
    p = Participant(
        lti_issuer="https://lms.example.edu",
        lms_user_reference=f"user-{uuid.uuid4()}",
    )
    pol = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
    db.add_all([p, pol])
    db.flush()
    sess = ExamSession(
        participant_id=p.id,
        policy_config_id=pol.id,
        lti_issuer="https://lms.example.edu",
        lti_context_id="ctx-ret",
        exam_reference="exam-ret",
        attempt_reference=str(uuid.uuid4()),
        status=SessionStatus.TERMINATED if with_termination else SessionStatus.COMPLETED,
        consent_recorded_at=now - timedelta(days=40),
        started_at=now - timedelta(days=40),
    )
    db.add(sess)
    db.flush()
    flag = Flag(
        exam_session_id=sess.id,
        policy_config_id=pol.id,
        severity=FlagSeverity.CRITICAL if with_termination else FlagSeverity.MEDIUM,
        rule_code="second_person" if with_termination else "gaze_away",
        detail={"summary": "test flag"},
        confidence_lower=0.8,
        confidence_score=0.9,
        confidence_upper=0.95,
        triggered_termination=with_termination,
    )
    db.add(flag)
    db.flush()

    term_id = None
    event_id = None
    if with_termination:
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
        event_id = ev.id

    key = build_storage_key(sess.id, flag.id, "clip")
    if store is not None:
        store.upload(key, b"fake-video-bytes")
    expires_at = now - timedelta(days=1) if expired else now + timedelta(days=10)
    artifact = EvidenceArtifact(
        flag_id=flag.id,
        kind=EvidenceKind.CLIP,
        storage_uri=f"s3://{key}",
        content_sha256="a" * 64,
        media_type="video/webm",
        byte_size=16,
        capture_started_at=now - timedelta(days=40),
        capture_ended_at=now - timedelta(days=40) + timedelta(seconds=10),
        retention_expires_at=expires_at,
    )
    db.add(artifact)
    db.commit()
    return artifact.id, key, term_id, event_id


def test_run_retention_job_happy_path_disposes_resources(tmp_path: Path) -> None:
    db_path, seed_engine, seed_factory = _make_sqlite_file_db(tmp_path)
    now = datetime.now(timezone.utc)
    store = InMemoryEvidenceStore()
    close_spy = MagicMock()
    store.close = close_spy  # type: ignore[attr-defined]

    with seed_factory() as db:
        exp_id, exp_key, term_id, ev_id = _seed_expired_artifact(
            db, store, now=now, expired=True, with_termination=True
        )
        keep_id, keep_key, _, _ = _seed_expired_artifact(
            db, store, now=now, expired=False, with_termination=False
        )
    seed_engine.dispose()

    dispose_spy = MagicMock()

    def _engine_factory(url: str):
        eng = create_engine(url, connect_args={"check_same_thread": False})
        orig_dispose = eng.dispose

        def _wrapped():
            dispose_spy()
            orig_dispose()

        eng.dispose = _wrapped  # type: ignore[method-assign]
        return eng

    rc = run_retention_job(
        settings=Settings(
            database_url=f"sqlite:///{db_path}",
            app_env="production",
            use_hardcoded_policy=False,
        ),
        batch_size=10,
        now=now,
        engine_factory=_engine_factory,
        store_factory=lambda: store,
    )
    assert rc == 0
    close_spy.assert_called_once()
    dispose_spy.assert_called_once()
    assert not store.exists(exp_key)
    assert store.exists(keep_key)

    verify_engine = create_engine(f"sqlite:///{db_path}")
    try:
        with sessionmaker(bind=verify_engine)() as db:
            assert db.get(EvidenceArtifact, exp_id) is None
            assert db.get(EvidenceArtifact, keep_id) is not None
            # Immutable audit rows must remain intact.
            assert db.get(TerminationRecord, term_id) is not None
            assert db.get(TerminationDeliveryEvent, ev_id) is not None
    finally:
        verify_engine.dispose()


def test_run_retention_job_returns_nonzero_on_storage_error_and_cleans_up(
    tmp_path: Path,
) -> None:
    from proctoring_engine.evidence import EvidenceStoreError

    db_path, seed_engine, seed_factory = _make_sqlite_file_db(tmp_path)
    now = datetime.now(timezone.utc)
    with seed_factory() as db:
        exp_id, _, _, _ = _seed_expired_artifact(db, None, now=now, expired=True)
    seed_engine.dispose()

    failing_store = MagicMock()
    failing_store.delete.side_effect = EvidenceStoreError("S3 outage")
    dispose_spy = MagicMock()

    def _engine_factory(url: str):
        eng = create_engine(url, connect_args={"check_same_thread": False})
        orig_dispose = eng.dispose
        eng.dispose = lambda: (dispose_spy(), orig_dispose())  # type: ignore[method-assign]
        return eng

    rc = run_retention_job(
        settings=Settings(
            database_url=f"sqlite:///{db_path}",
            app_env="production",
            use_hardcoded_policy=False,
        ),
        now=now,
        engine_factory=_engine_factory,
        store_factory=lambda: failing_store,
    )
    assert rc == 1
    failing_store.close.assert_called_once()
    dispose_spy.assert_called_once()

    verify_engine = create_engine(f"sqlite:///{db_path}")
    try:
        with sessionmaker(bind=verify_engine)() as db:
            # Blob deletion failed, so DB row must remain for retry.
            assert db.get(EvidenceArtifact, exp_id) is not None
    finally:
        verify_engine.dispose()


def test_run_retention_job_dry_run_skips_storage_and_deletion(tmp_path: Path) -> None:
    db_path, seed_engine, seed_factory = _make_sqlite_file_db(tmp_path)
    now = datetime.now(timezone.utc)
    with seed_factory() as db:
        exp_id, _, _, _ = _seed_expired_artifact(db, None, now=now, expired=True)
    seed_engine.dispose()

    store_factory = MagicMock()
    rc = run_retention_job(
        settings=Settings(
            database_url=f"sqlite:///{db_path}",
            app_env="production",
            use_hardcoded_policy=False,
        ),
        dry_run=True,
        now=now,
        store_factory=store_factory,
    )
    assert rc == 0
    store_factory.assert_not_called()

    verify_engine = create_engine(f"sqlite:///{db_path}")
    try:
        with sessionmaker(bind=verify_engine)() as db:
            assert db.get(EvidenceArtifact, exp_id) is not None
    finally:
        verify_engine.dispose()


def test_run_retention_job_boot_guard_and_missing_s3_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine_factory = MagicMock()
    with pytest.raises(RuntimeError, match="USE_HARDCODED_POLICY=true is forbidden"):
        run_retention_job(
            settings=Settings(
                database_url="sqlite:///:memory:",
                app_env="production",
                use_hardcoded_policy=True,
            ),
            engine_factory=engine_factory,
        )
    engine_factory.assert_not_called()

    for var in ("S3_ENDPOINT_URL", "S3_ACCESS_KEY", "S3_SECRET_KEY", "S3_BUCKET"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError, match="S3_ENDPOINT_URL"):
        run_retention_job(
            settings=Settings(
                database_url="sqlite:///:memory:",
                app_env="production",
                use_hardcoded_policy=False,
            ),
            engine_factory=engine_factory,
        )
    engine_factory.assert_not_called()


def test_run_retention_deletion_savepoint_isolates_single_row_failure(
    tmp_path: Path,
) -> None:
    _, engine, factory = _make_sqlite_file_db(tmp_path)
    now = datetime.now(timezone.utc)
    store = InMemoryEvidenceStore()
    try:
        with factory() as db:
            ids = [_seed_expired_artifact(db, store, now=now, expired=True)[0] for _ in range(3)]
            ids.sort()
            bad_id = ids[1]

            orig_flush = db.flush
            failed_once = [False]

            def _flaky_flush(*args, **kwargs):
                if not failed_once[0]:
                    for obj in db.deleted:
                        if isinstance(obj, EvidenceArtifact) and obj.id == bad_id:
                            failed_once[0] = True
                            raise RuntimeError("simulated row delete failure")
                return orig_flush(*args, **kwargs)

            db.flush = _flaky_flush  # type: ignore[method-assign]
            result = run_retention_deletion(db, store, now=now, batch_size=10)

            assert result.artifacts_deleted == 2
            assert result.storage_errors == 0
            assert result.row_errors == 1
            assert result.commit_failed is False

        with factory() as db:
            assert db.get(EvidenceArtifact, ids[0]) is None
            assert db.get(EvidenceArtifact, ids[1]) is not None
            assert db.get(EvidenceArtifact, ids[2]) is None
    finally:
        engine.dispose()


def test_run_retention_job_exits_nonzero_on_row_or_commit_error(
    tmp_path: Path,
) -> None:
    from proctoring_engine.evidence.retention import RetentionDeletionResult
    from unittest.mock import patch

    db_path, seed_engine, _ = _make_sqlite_file_db(tmp_path)
    seed_engine.dispose()
    now = datetime.now(timezone.utc)

    for res in (
        RetentionDeletionResult(artifacts_deleted=1, storage_errors=0, row_errors=1),
        RetentionDeletionResult(artifacts_deleted=0, storage_errors=0, commit_failed=True),
    ):
        with patch("proctoring_engine.retention.run_retention_deletion", return_value=res):
            rc = run_retention_job(
                settings=Settings(
                    database_url=f"sqlite:///{db_path}",
                    app_env="production",
                    use_hardcoded_policy=False,
                ),
                now=now,
                store_factory=lambda: InMemoryEvidenceStore(),
            )
            assert rc == 1


def test_retention_cli_env_parsing_and_cleanup_on_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proctoring_engine.evidence.retention import _extract_storage_key
    from proctoring_engine.retention import main as retention_main

    assert _extract_storage_key("s3://") is None
    assert _extract_storage_key("s3://   ") is None
    assert _extract_storage_key("http://bad") is None
    assert _extract_storage_key("s3://evidence/a/b/clip.webm") == "evidence/a/b/clip.webm"

    monkeypatch.setenv("RETENTION_BATCH_SIZE", "   ")
    monkeypatch.setenv("RETENTION_MAX_BATCHES", "")
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "proctoring_engine.retention.run_retention_job",
        lambda **kw: (captured.update(kw), 0)[1],
    )
    assert retention_main([]) == 0
    assert captured["batch_size"] == 100
    assert captured["max_batches"] is None

    monkeypatch.setenv("RETENTION_BATCH_SIZE", "0")
    with pytest.raises(ValueError, match="RETENTION_BATCH_SIZE"):
        retention_main([])

    monkeypatch.setenv("RETENTION_BATCH_SIZE", "abc")
    with pytest.raises(ValueError, match="RETENTION_BATCH_SIZE"):
        retention_main([])
    # Explicit CLI arg overrides invalid env var cleanly.
    assert retention_main(["--batch-size", "25"]) == 0
    assert captured["batch_size"] == 25

    # Verify store.close() and engine.dispose() still run if db.close() raises.
    db_path, seed_engine, _ = _make_sqlite_file_db(tmp_path)
    seed_engine.dispose()
    store_close = MagicMock()
    store = InMemoryEvidenceStore()
    store.close = store_close  # type: ignore[attr-defined]
    eng_dispose = MagicMock()

    def _eng_factory(url: str):
        eng = create_engine(url, connect_args={"check_same_thread": False})
        orig_d = eng.dispose
        eng.dispose = lambda: (eng_dispose(), orig_d())  # type: ignore[method-assign]
        return eng

    from unittest.mock import patch

    with patch(
        "proctoring_engine.retention.run_retention_deletion",
        side_effect=lambda db, *a, **kw: (
            setattr(db, "close", lambda: (_ for _ in ()).throw(RuntimeError("db close boom"))),
            MagicMock(artifacts_deleted=0, storage_errors=0, row_errors=0, commit_failed=False),
        )[1],
    ):
        rc = run_retention_job(
            settings=Settings(
                database_url=f"sqlite:///{db_path}",
                app_env="production",
                use_hardcoded_policy=False,
            ),
            engine_factory=_eng_factory,
            store_factory=lambda: store,
        )
    assert rc == 0
    store_close.assert_called_once()
    eng_dispose.assert_called_once()


def test_run_retention_deletion_tolerates_404_and_honors_max_batches(
    tmp_path: Path,
) -> None:
    _, engine, factory = _make_sqlite_file_db(tmp_path)
    now = datetime.now(timezone.utc)
    try:
        with factory() as db:
            ids = [_seed_expired_artifact(db, None, now=now, expired=True)[0] for _ in range(3)]

            store = MagicMock()
            store.delete.side_effect = EvidenceNotFoundError("already gone")

            # Bound to 1 batch of 2 rows -> 1 row stays for next run.
            r1 = run_retention_deletion(db, store, now=now, batch_size=2, max_batches=1)
            assert r1.artifacts_deleted == 2
            assert r1.storage_errors == 0

            # Second run drains the final row cleanly.
            r2 = run_retention_deletion(db, store, now=now, batch_size=2)
            assert r2.artifacts_deleted == 1
            assert r2.storage_errors == 0

        with factory() as db:
            assert all(db.get(EvidenceArtifact, i) is None for i in ids)

        with pytest.raises(ValueError, match="batch_size"):
            with factory() as db:
                run_retention_deletion(db, MagicMock(), now=now, batch_size=0)
        with pytest.raises(ValueError, match="max_batches"):
            with factory() as db:
                run_retention_deletion(db, MagicMock(), now=now, max_batches=0)
    finally:
        engine.dispose()


def test_s3_evidence_store_close_delegates_to_boto_client() -> None:
    inst = S3EvidenceStore.__new__(S3EvidenceStore)
    fake_client = MagicMock()
    inst._client = fake_client
    inst.close()
    fake_client.close.assert_called_once()
