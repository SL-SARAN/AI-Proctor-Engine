"""PostgreSQL tests for Layer 2 student-level active exam lock in process_launch."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from proctoring_engine.lti.claims import LtiIdToken
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.lti.service import (
    LtiLaunchError,
    LtiLaunchErrorCode,
    process_launch,
)
from proctoring_engine.models import (
    ExamSession,
    PolicyConfig,
    SessionStatus,
)

# pyrefly: ignore [missing-import]
from tests.integration.conftest import _is_postgres, _reset_database


LEARNER_URI = "http://purl.imsglobal.org/vocab/lis/v2/membership#Learner"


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


def _settings() -> LtiSettings:
    return LtiSettings(
        tool_client_id="client-id",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )


def _claims(settings: LtiSettings, *, subject: str, resource_id: str) -> LtiIdToken:
    now = int(datetime.now(timezone.utc).timestamp())
    return LtiIdToken.from_jwt_payload(
        {
            "iss": "https://lms.example.edu",
            "aud": settings.tool_client_id,
            "sub": subject,
            "exp": now + 300,
            "iat": now,
            "nonce": f"nonce-{uuid.uuid4()}",
            "name": "Student",
            "https://purl.imsglobal.org/spec/lti/claim/message_type": "LtiResourceLinkRequest",
            "https://purl.imsglobal.org/spec/lti/claim/version": "1.3.0",
            "https://purl.imsglobal.org/spec/lti/claim/deployment_id": "dep-1",
            "https://purl.imsglobal.org/spec/lti/claim/target_link_uri": settings.launch_url,
            "https://purl.imsglobal.org/spec/lti/claim/tool_platform": {
                "guid": "platform-guid",
                "name": "Example LMS",
                "product_family_code": "canvas",
            },
            "https://purl.imsglobal.org/spec/lti/claim/roles": [LEARNER_URI],
            "https://purl.imsglobal.org/spec/lti/claim/context": {"id": "ctx-1"},
            "https://purl.imsglobal.org/spec/lti/claim/resource_link": {"id": resource_id},
            "https://purl.imsglobal.org/spec/lti/claim/custom": {
                "policy_config_name": "default-pg"
            },
        }
    )


def test_active_session_lock_serializes_concurrent_launches_postgres() -> None:
    import threading
    import time

    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_pre_ping=True)
    try:
        settings = _settings()
        with Session(engine) as db:
            db.add(PolicyConfig(name="default-pg", is_active=True))
            db.commit()

        # Seed the participant row via an initial launch whose session ends COMPLETED
        with Session(engine) as db:
            prior = process_launch(
                db,
                _claims(settings, subject="pg-race-student", resource_id="exam-0"),
                AppRole.LEARNER,
                settings=settings,
            )
            prior.exam_session.status = SessionStatus.COMPLETED
            db.commit()

        holder_acquired = threading.Event()
        release_holder = threading.Event()
        timestamps: dict[str, float] = {}
        second_error: list[Exception] = []

        def _holder() -> None:
            with Session(engine) as db:
                res = process_launch(
                    db,
                    _claims(settings, subject="pg-race-student", resource_id="exam-1"),
                    AppRole.LEARNER,
                    settings=settings,
                )
                res.exam_session.status = SessionStatus.ACTIVE
                holder_acquired.set()
                release_holder.wait(timeout=5.0)
                db.commit()
                timestamps["holder_committed_at"] = time.monotonic()

        def _second_launcher() -> None:
            holder_acquired.wait(timeout=5.0)
            with Session(engine) as db:
                try:
                    process_launch(
                        db,
                        _claims(settings, subject="pg-race-student", resource_id="exam-2"),
                        AppRole.LEARNER,
                        settings=settings,
                    )
                    db.commit()
                except Exception as exc:  # noqa: BLE001
                    db.rollback()
                    second_error.append(exc)
                finally:
                    timestamps["second_finished_at"] = time.monotonic()

        t1 = threading.Thread(target=_holder)
        t2 = threading.Thread(target=_second_launcher)
        t1.start()
        t2.start()
        assert holder_acquired.wait(timeout=5.0)
        time.sleep(0.25)
        release_holder.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive()
        assert not t2.is_alive()

        assert len(second_error) == 1
        assert isinstance(second_error[0], LtiLaunchError)
        assert second_error[0].code == LtiLaunchErrorCode.ACTIVE_SESSION_EXISTS
        assert timestamps["second_finished_at"] >= timestamps["holder_committed_at"]
    finally:
        engine.dispose()


def test_activate_session_blocks_two_pending_sessions_postgres() -> None:
    """Two PENDING sessions for the same participant serialize on Participant
    FOR UPDATE during WS activation so only one can transition to ACTIVE.
    """
    import threading
    from proctoring_engine.websocket.routes import _activate_session

    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_pre_ping=True)
    try:
        settings = _settings()
        with Session(engine) as db:
            db.add(PolicyConfig(name="default-pg", is_active=True))
            db.commit()

        with Session(engine) as db:
            s1 = process_launch(
                db,
                _claims(settings, subject="pg-two-pending", resource_id="exam-1"),
                AppRole.LEARNER,
                settings=settings,
            ).exam_session
            s2 = process_launch(
                db,
                _claims(settings, subject="pg-two-pending", resource_id="exam-2"),
                AppRole.LEARNER,
                settings=settings,
            ).exam_session
            db.commit()
            s1_id, s2_id = s1.id, s2.id

        barrier = threading.Barrier(2)
        results: list[tuple[str, bool, str | None]] = []
        results_lock = threading.Lock()

        def _worker(label: str, sid: uuid.UUID) -> None:
            with Session(engine) as db:
                sess = db.get(ExamSession, sid)
                assert sess is not None
                barrier.wait(timeout=5.0)
                ok, err = _activate_session(db, sess)
                with results_lock:
                    results.append((label, ok, err))

        t1 = threading.Thread(target=_worker, args=("s1", s1_id))
        t2 = threading.Thread(target=_worker, args=("s2", s2_id))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive()
        assert not t2.is_alive()

        ok_results = [r for r in results if r[1] is True]
        blocked_results = [r for r in results if r[1] is False]
        assert len(ok_results) == 1
        assert len(blocked_results) == 1
        assert blocked_results[0][2] == "other_active"

        with Session(engine) as db:
            statuses = sorted(
                s.value for s in db.execute(select(ExamSession.status)).scalars().all()
            )
            assert statuses == ["active", "pending"]
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "blocking_status", [SessionStatus.ACTIVE, SessionStatus.REINSTATED]
)
def test_active_session_lock_postgres(blocking_status: SessionStatus) -> None:
    url = _get_integration_url()
    _reset_database(url)
    command.upgrade(_get_alembic_config(url), "head")

    engine = create_engine(url, pool_pre_ping=True)
    try:
        settings = _settings()
        with Session(engine) as db:
            db.add(PolicyConfig(name="default-pg", is_active=True))
            db.commit()

        with Session(engine) as db:
            first = process_launch(
                db,
                _claims(settings, subject="pg-student-1", resource_id="exam-1"),
                AppRole.LEARNER,
                settings=settings,
            )
            first.exam_session.status = blocking_status
            db.commit()
            first_id = first.exam_session.id

        with Session(engine) as db:
            with pytest.raises(LtiLaunchError) as exc_info:
                process_launch(
                    db,
                    _claims(settings, subject="pg-student-1", resource_id="exam-2"),
                    AppRole.LEARNER,
                    settings=settings,
                )
            assert exc_info.value.code == LtiLaunchErrorCode.ACTIVE_SESSION_EXISTS
            db.rollback()

        with Session(engine) as db:
            rows = db.execute(select(ExamSession)).scalars().all()
            assert [r.id for r in rows] == [first_id]
    finally:
        engine.dispose()
