"""PostgreSQL 15 integration test for migration 20261228_0006 and LMS outbox."""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from proctoring_engine.models import (
    ExamSession,
    LmsDeliveryOutbox,
    LmsDeliveryStatus,
    Participant,
    PolicyConfig,
    SessionStatus,
)
from proctoring_engine.orchestration._lms_delivery import (
    LmsDeliveryAlreadyDeliveredError,
    LmsDeliveryResponse,
    process_due_lms_deliveries,
    retry_lms_delivery,
)
from proctoring_engine.orchestration._state_machine import apply_transition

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


def test_lms_delivery_outbox_migration_and_skip_locked_postgres() -> None:
    url = _get_integration_url()
    prev_db_url = os.environ.get("DATABASE_URL")
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_pre_ping=True)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        now = datetime.now(timezone.utc)
        with Session(engine) as db:
            p = Participant(
                lti_issuer="https://lms.example.edu",
                lms_user_reference=f"pg-lms-{uuid.uuid4()}",
            )
            pol = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
            db.add_all([p, pol])
            db.flush()
            sess = ExamSession(
                participant_id=p.id,
                policy_config_id=pol.id,
                lti_issuer="https://lms.example.edu",
                lti_context_id="ctx-1",
                exam_reference="exam-1",
                attempt_reference=str(uuid.uuid4()),
                status=SessionStatus.ACTIVE,
                consent_recorded_at=now,
                started_at=now,
            )
            db.add(sess)
            db.flush()
            apply_transition(sess, SessionStatus.TERMINATED, db=db, commit=True)
            outbox_id = (
                db.execute(select(LmsDeliveryOutbox.id)).scalar_one()
            )

        # Two concurrent workers with FOR UPDATE SKIP LOCKED must claim the
        # single outbox row EXACTLY ONCE (no duplicate HTTP sends).
        sent_keys: list[str] = []
        sent_lock = threading.Lock()
        barrier = threading.Barrier(2)

        class _BarrierTransport:
            def send(self, _url: str, *, payload: dict, idempotency_key: str) -> LmsDeliveryResponse:
                with sent_lock:
                    sent_keys.append(idempotency_key)
                return LmsDeliveryResponse(status_code=200)

        counts: list[int] = []

        def _worker() -> None:
            barrier.wait(timeout=5.0)
            c = process_due_lms_deliveries(
                lambda: factory(),
                transport=_BarrierTransport(),
                callback_url="https://lms.example.edu/cb",
                now=now + timedelta(seconds=1),
            )
            with sent_lock:
                counts.append(c)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive()
        assert not t2.is_alive()

        assert sorted(counts) == [0, 1]
        assert len(sent_keys) == 1

        with Session(engine) as db:
            row = db.get(LmsDeliveryOutbox, outbox_id)
            assert row is not None
            assert row.status == LmsDeliveryStatus.DELIVERED
            with pytest.raises(LmsDeliveryAlreadyDeliveredError):
                retry_lms_delivery(db, outbox_id)

        # Verify downgrade drops table and enum type cleanly, then re-upgrade
        cfg = _get_alembic_config(url)
        command.downgrade(cfg, "20261227_0005")
        with Session(engine) as db:
            assert (
                db.execute(
                    text("SELECT to_regclass('public.lms_delivery_outbox')")
                ).scalar_one()
                is None
            )
            assert (
                db.execute(
                    text(
                        "SELECT 1 FROM pg_type WHERE typname = 'lms_delivery_status'"
                    )
                ).scalar_one_or_none()
                is None
            )
        command.upgrade(cfg, "head")
    finally:
        engine.dispose()
        if prev_db_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_db_url
