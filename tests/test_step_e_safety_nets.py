"""Tests for Step E: post_seal_evidence hardening & pre-pilot PolicySnapshot safety nets."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from proctoring_engine.config import (
    Settings,
    assert_policy_config_safe,
    get_settings,
)
from proctoring_engine.evidence import InMemoryEvidenceStore
from proctoring_engine.fusion.aggregator import (
    PolicySnapshot,
    SessionContext,
)
from proctoring_engine.fusion.exemptions import ExemptionRecord, SUPPRESSED_SEVERITY
from proctoring_engine.inference._types import (
    ConfidenceInterval,
    ObjectDetectionResult,
)
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.lti.session_token import issue_session_token
from proctoring_engine.models import (
    AdminRole,
    AdminUser,
    Base,
    EvidenceArtifact,
    ExamSession,
    Flag,
    FlagSeverity,
    LivenessAction,
    MediumScoreAction,
    Participant,
    PolicyConfig,
    SessionStatus,
)
from proctoring_engine.orchestration import (
    OrchestrationSettings,
    build_orchestration_router,
)
from proctoring_engine.orchestration._routes import _OrchestrationDeps
from proctoring_engine.websocket import TelemetryEventBuffer, build_ws_router
from proctoring_engine.websocket.routes import _WsRouterDeps


def _make_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def _lti_settings() -> LtiSettings:
    return LtiSettings(
        tool_client_id="client-id",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )


def _orch_settings(retention_seconds: int = 3600) -> OrchestrationSettings:
    return OrchestrationSettings(
        internal_terminate_token="t" * 40,
        retention_default_seconds=retention_seconds,
    )


def _seed_two_sessions_and_admin(factory):
    now = datetime.now(timezone.utc)
    with factory() as db:
        p1 = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="u-1")
        p2 = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="u-2")
        admin_part = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="admin-1")
        admin = AdminUser(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="admin-1",
            role=AdminRole.ADMIN,
        )
        pol = PolicyConfig(name="pol-e", is_active=True)
        db.add_all([p1, p2, admin_part, admin, pol])
        db.flush()

        s1 = ExamSession(
            participant_id=p1.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.ACTIVE,
            consent_recorded_at=now,
            started_at=now,
        )
        s1_other = ExamSession(
            participant_id=p1.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-2",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.COMPLETED,
            consent_recorded_at=now,
            started_at=now,
        )
        s2 = ExamSession(
            participant_id=p2.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.ACTIVE,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add_all([s1, s1_other, s2])
        db.flush()

        f1 = Flag(
            exam_session_id=s1.id,
            policy_config_id=pol.id,
            rule_code="second_person",
            severity=FlagSeverity.CRITICAL,
            confidence_score=0.95,
            confidence_lower=0.9,
            confidence_upper=0.99,
            triggered_termination=True,
            detail={},
        )
        f2 = Flag(
            exam_session_id=s2.id,
            policy_config_id=pol.id,
            rule_code="second_person",
            severity=FlagSeverity.CRITICAL,
            confidence_score=0.95,
            confidence_lower=0.9,
            confidence_upper=0.99,
            triggered_termination=True,
            detail={},
        )
        db.add_all([f1, f2])
        db.commit()
        return {
            "now": now,
            "p1_id": p1.id,
            "p2_id": p2.id,
            "admin_part_id": admin_part.id,
            "s1_id": s1.id,
            "s1_other_id": s1_other.id,
            "s2_id": s2.id,
            "f1_id": f1.id,
            "f2_id": f2.id,
        }


# ---------------------------------------------------------------------------
# 1. post_seal_evidence hardening
# ---------------------------------------------------------------------------


def test_post_seal_evidence_requires_auth_matching_session_and_sets_retention() -> None:
    _, factory = _make_db()
    ids = _seed_two_sessions_and_admin(factory)
    lti = _lti_settings()
    orch = _orch_settings(retention_seconds=7200)
    store = InMemoryEvidenceStore()

    app = FastAPI()
    app.include_router(
        build_orchestration_router(
            _OrchestrationDeps(
                settings=orch,
                lti_settings=lti,
                get_db=lambda: factory(),
                evidence_store=store,
            )
        )
    )
    client = TestClient(app)

    params = {
        "artifact_type": "event_export",
        "media_type": "application/json",
        "capture_started_at": ids["now"].isoformat(),
    }
    files = {"blob": ("ev.json", b'{"ok":true}', "application/json")}

    # 1. Unauthenticated caller rejected
    r_no_auth = client.post(
        f"/sessions/{ids['s1_id']}/flags/{ids['f1_id']}/evidence",
        params=params,
        files=files,
    )
    assert r_no_auth.status_code == 401

    # 2. Different learner token rejected
    tok_p2 = issue_session_token(
        ids["p2_id"], ids["s2_id"], AppRole.LEARNER, settings=lti, now=ids["now"]
    )
    r_other_user = client.post(
        f"/sessions/{ids['s1_id']}/flags/{ids['f1_id']}/evidence",
        headers={"Authorization": f"Bearer {tok_p2}"},
        params=params,
        files=files,
    )
    assert r_other_user.status_code == 403

    # 3. Same learner with token for a DIFFERENT session_id rejected
    tok_s1_other = issue_session_token(
        ids["p1_id"], ids["s1_other_id"], AppRole.LEARNER, settings=lti, now=ids["now"]
    )
    r_wrong_session = client.post(
        f"/sessions/{ids['s1_id']}/flags/{ids['f1_id']}/evidence",
        headers={"Authorization": f"Bearer {tok_s1_other}"},
        params=params,
        files=files,
    )
    assert r_wrong_session.status_code == 403

    # 4. Learner with valid token for s1 trying to seal onto s2's flag rejected
    #    with NO orphan blob written to the evidence store.
    tok_s1 = issue_session_token(
        ids["p1_id"], ids["s1_id"], AppRole.LEARNER, settings=lti, now=ids["now"]
    )
    r_wrong_flag = client.post(
        f"/sessions/{ids['s1_id']}/flags/{ids['f2_id']}/evidence",
        headers={"Authorization": f"Bearer {tok_s1}"},
        params=params,
        files=files,
    )
    assert r_wrong_flag.status_code == 403
    assert store._blobs == {}

    # 4b. Admin token also blocked on cross-session flag mismatch, allowed on s2/f2.
    admin_tok = issue_session_token(
        ids["admin_part_id"], ids["s1_id"], AppRole.ADMIN, settings=lti, now=ids["now"]
    )
    r_admin_wrong_flag = client.post(
        f"/sessions/{ids['s1_id']}/flags/{ids['f2_id']}/evidence",
        headers={"Authorization": f"Bearer {admin_tok}"},
        params=params,
        files=files,
    )
    assert r_admin_wrong_flag.status_code == 403
    assert store._blobs == {}
    r_admin_ok = client.post(
        f"/sessions/{ids['s2_id']}/flags/{ids['f2_id']}/evidence",
        headers={"Authorization": f"Bearer {admin_tok}"},
        params=params,
        files=files,
    )
    assert r_admin_ok.status_code == 201, r_admin_ok.text

    # 5. Valid owner sealing WITHOUT retention_expires_at gets default +7200s
    before = datetime.now(timezone.utc)
    r_ok = client.post(
        f"/sessions/{ids['s1_id']}/flags/{ids['f1_id']}/evidence",
        headers={"Authorization": f"Bearer {tok_s1}"},
        params=params,
        files=files,
    )
    after = datetime.now(timezone.utc)
    assert r_ok.status_code == 201, r_ok.text

    with factory() as db:
        art = db.query(EvidenceArtifact).filter_by(flag_id=ids["f1_id"]).one()
        ret = art.retention_expires_at
        if ret.tzinfo is None:
            ret = ret.replace(tzinfo=timezone.utc)
        assert ret >= before + timedelta(seconds=7190)
        assert ret <= after + timedelta(seconds=7210)


# ---------------------------------------------------------------------------
# 2. POST /admin/policy-config active_in_live_ws indicator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_val,wired,is_active,expected",
    [
        ("true", False, True, False),
        ("false", False, True, False),  # honest while live /ws lookup is unwired
        ("false", True, True, True),
        ("false", True, False, False),  # inactive row is never live
    ],
)
def test_admin_policy_config_reports_active_in_live_ws(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str,
    wired: bool,
    is_active: bool,
    expected: bool,
) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("USE_HARDCODED_POLICY", env_val)

    _, factory = _make_db()
    ids = _seed_two_sessions_and_admin(factory)
    lti = _lti_settings()
    orch = _orch_settings()

    app = FastAPI()
    app.include_router(
        build_orchestration_router(
            _OrchestrationDeps(
                settings=orch,
                lti_settings=lti,
                get_db=lambda: factory(),
                evidence_store=InMemoryEvidenceStore(),
                live_ws_policy_wired=wired,
            )
        )
    )
    client = TestClient(app)
    admin_token = issue_session_token(
        ids["admin_part_id"],
        ids["s1_id"],
        AppRole.ADMIN,
        settings=lti,
        now=ids["now"],
    )

    resp = client.post(
        "/admin/policy-config",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"name": f"pol-{env_val}-{wired}-{is_active}", "is_active": is_active},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["active_in_live_ws"] is expected

    get_resp = client.get(
        "/admin/policy-config",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert get_resp.status_code == 200
    created_id = resp.json()["id"]
    matching = [row for row in get_resp.json() if row["id"] == created_id]
    assert len(matching) == 1
    assert matching[0]["active_in_live_ws"] is expected


# ---------------------------------------------------------------------------
# 3. Boot guard & PolicySnapshot / SessionContext defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("app_env", ["staging", "prod", "production", "PROD"])
def test_boot_guard_blocks_hardcoded_policy_in_non_dev(app_env: str) -> None:
    with pytest.raises(RuntimeError, match="USE_HARDCODED_POLICY=true is forbidden"):
        assert_policy_config_safe(
            Settings(
                database_url="sqlite:///:memory:",
                app_env=app_env,
                use_hardcoded_policy=True,
            )
        )


def test_boot_guard_allows_non_dev_when_disabled_and_dev_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_policy_config_safe(
        Settings(
            database_url="sqlite:///:memory:",
            app_env="prod",
            use_hardcoded_policy=False,
        )
    )
    assert_policy_config_safe(
        Settings(
            database_url="sqlite:///:memory:",
            app_env="development",
            use_hardcoded_policy=True,
        )
    )

    monkeypatch.setenv("USE_HARDCODED_POLICY", "not-a-bool")
    with pytest.raises(ValueError, match="USE_HARDCODED_POLICY"):
        get_settings()


def test_fastapi_lifespan_fails_fast_in_prod_when_unset_default_hardcoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from proctoring_engine.api import app as fastapi_app

    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.delenv("USE_HARDCODED_POLICY", raising=False)
    with pytest.raises(RuntimeError, match="USE_HARDCODED_POLICY=true is forbidden"):
        with TestClient(fastapi_app):
            pass


def test_fastapi_lifespan_fails_fast_in_prod_with_hardcoded_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from proctoring_engine.api import app as fastapi_app

    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "true")
    with pytest.raises(RuntimeError, match="USE_HARDCODED_POLICY=true is forbidden"):
        with TestClient(fastapi_app):
            pass


def test_policy_snapshot_and_session_context_defaults() -> None:
    snap = PolicySnapshot.default_hardcoded()
    assert snap.medium_score_action is MediumScoreAction.AUTO_TERMINATE
    assert snap.liveness_check_enabled is False

    ctx = SessionContext(
        exam_session_id=uuid.uuid4(),
        participant_id=uuid.uuid4(),
        exam_reference="exam-1",
        policy_config_id=uuid.uuid4(),
    )
    assert ctx.exemptions == frozenset()
    assert ctx.allowed_reference_materials == "closed_book"
    assert ctx.enrollment_embedding is None
    assert ctx.policy_snapshot is None


# ---------------------------------------------------------------------------
# 4. /ws integration test with non-default PolicySnapshot + exemption
# ---------------------------------------------------------------------------


def test_ws_honors_injected_custom_policy_snapshot_and_exemption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from proctoring_engine.orchestration._frame_dispatcher import FrameDispatcher

    captured: list[FrameDispatcher] = []
    orig_init = FrameDispatcher.__init__

    def _capture_init(self, *, config, event_buffer):
        orig_init(self, config=config, event_buffer=event_buffer)
        captured.append(self)

    monkeypatch.setattr(FrameDispatcher, "__init__", _capture_init)

    _, factory = _make_db()
    now = datetime.now(timezone.utc)
    # Create a CLEAN session with NO pre-existing second_person Flag so Step C's
    # DB rehydration does not suppress the new custom-policy detection.
    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="custom-pol-student",
        )
        pol = PolicyConfig(name="pol-custom", is_active=True)
        db.add_all([participant, pol])
        db.flush()
        fresh_session = ExamSession(
            participant_id=participant.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.PENDING,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add(fresh_session)
        db.commit()
        p1_id, s_id = participant.id, fresh_session.id
    lti = _lti_settings()

    exemption = ExemptionRecord(
        id=uuid.uuid4(),
        participant_id=p1_id,
        object_class="cell phone",
        exam_reference="exam-1",
        effective_at=now - timedelta(hours=1),
        expires_at=now + timedelta(hours=1),
    )
    custom_policy = PolicySnapshot(
        terminate_on_second_face=True,
        second_face_confirmation_frames=1,  # Non-default (hardcoded is 3)
        liveness_check_enabled=True,  # Non-default (hardcoded is False)
        liveness_check_action=LivenessAction.MEDIUM_ACCUMULATE,
    )

    app = FastAPI()
    app.include_router(
        build_ws_router(
            _WsRouterDeps(
                settings=lti,
                get_db=lambda: factory(),
                event_buffer=TelemetryEventBuffer(maxlen=64),
                heartbeat_interval_seconds=300.0,
                heartbeat_timeout_seconds=300.0,
                policy_snapshot_factory=lambda: custom_policy,
                exemptions_factory=lambda _pid: frozenset({exemption}),
            )
        )
    )
    client = TestClient(app)
    token = issue_session_token(
        p1_id, s_id, AppRole.LEARNER, settings=lti, now=now
    )

    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{token}"]
    ) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        assert len(captured) == 1
        disp = captured[0]
        assert disp._config.policy_snapshot.liveness_check_enabled is True
        assert disp._config.context.policy_snapshot is custom_policy
        assert exemption in disp._config.context.exemptions

        # Verify exemption suppresses object_detected to LOW without accumulating
        decisions = disp.aggregator.process_object_detection(
            ObjectDetectionResult(
                modality="object",
                event_type="detected",
                confidence=ConfidenceInterval(lower=0.9, score=0.9, upper=0.9),
                detected_class="cell phone",
            ),
            telemetry_event_id=uuid.uuid4(),
            now=now,
        )
        assert len(decisions) == 1
        assert decisions[0].severity == SUPPRESSED_SEVERITY
        assert decisions[0].suppressed_by_exemption_id == exemption.id
        assert decisions[0].score_delta == 0.0

        # Verify live /ws honors second_face_confirmation_frames=1 (not default 3)
        ws.send_json(
            {
                "type": "telemetry_light",
                "session_id": str(s_id),
                "captured_at": now.isoformat(),
                "payload": {
                    "modality": "face_presence",
                    "face_count": 2,
                    "confidence": 0.95,
                },
            }
        )
        msg = ws.receive_json()
        deadline = time.monotonic() + 3.0
        saw_kill_switch = msg["type"] == "kill_switch"
        while not saw_kill_switch and time.monotonic() < deadline:
            msg = ws.receive_json()
            if msg["type"] == "kill_switch":
                saw_kill_switch = True
        assert saw_kill_switch is True
        assert msg["payload"]["reason"] == "second_person"
