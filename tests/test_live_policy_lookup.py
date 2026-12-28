"""Tests for live DB/Redis PolicyConfig lookup, caching, invalidation,
and SessionContext immutability at WebSocket handshake."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import fakeredis
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from proctoring_engine.evidence import InMemoryEvidenceStore
from proctoring_engine.fusion.aggregator import PolicySnapshot
from proctoring_engine.fusion.policy_store import (
    InMemoryPolicyConfigCache,
    RedisPolicyConfigCache,
    invalidate_policy_cache_keys,
    load_enrollment_embedding,
    load_exemptions_for_participant,
    load_policy_snapshot_for_session,
    policy_cache_key_for_id,
    policy_cache_key_for_name,
)
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.lti.session_token import issue_session_token
from proctoring_engine.models import (
    AccommodationExemption,
    AdminRole,
    AdminUser,
    Base,
    EnrollmentReference,
    ExamSession,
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


def _orch_settings() -> OrchestrationSettings:
    return OrchestrationSettings(internal_terminate_token="t" * 40)


def test_policy_snapshot_from_orm_and_json_roundtrip() -> None:
    class _FakePolicy:
        terminate_on_second_face = False
        second_face_confirmation_frames = 5
        gaze_min_duration_ms = 1200
        gaze_window_seconds = 180
        gaze_warning_limit = 2
        gaze_termination_limit = 4
        medium_score_termination_threshold = Decimal("6.5000")
        medium_score_action = MediumScoreAction.FLAG_FOR_REVIEW
        liveness_check_enabled = True
        liveness_check_action = LivenessAction.MEDIUM_ACCUMULATE
        liveness_score_threshold = Decimal("0.7500")
        liveness_confirmation_frames = 2
        identity_similarity_threshold = Decimal("0.8000")
        identity_confirmation_frames = 4
        audio_noise_floor_dbfs = -25.5
        audio_speech_ratio_threshold = Decimal("0.4500")
        extra_rules = {
            "score_weights": {
                "browser_event": 2.5,
                "bad_bool": True,
                "bad_str": "nope",
            }
        }

    snap = PolicySnapshot.from_orm(_FakePolicy())
    assert snap.terminate_on_second_face is False
    assert snap.second_face_confirmation_frames == 5
    assert snap.medium_score_termination_threshold == 6.5
    assert snap.medium_score_action is MediumScoreAction.FLAG_FOR_REVIEW
    assert snap.liveness_check_enabled is True
    assert snap.liveness_check_action is LivenessAction.MEDIUM_ACCUMULATE
    assert snap.score_weights == {"browser_event": 2.5}

    roundtripped = PolicySnapshot.from_dict(json.loads(json.dumps(snap.to_dict())))
    assert roundtripped == snap


def test_inmemory_and_redis_policy_caches_ttl_and_corrupt_recovery() -> None:
    now = [1000.0]
    mem = InMemoryPolicyConfigCache(ttl_seconds=10, clock=lambda: now[0])
    snap = PolicySnapshot(second_face_confirmation_frames=7)
    key = policy_cache_key_for_id(uuid.uuid4())
    assert mem.get(key) is None
    mem.set(key, snap)
    assert mem.get(key) == snap
    now[0] = 1011.0
    assert mem.get(key) is None
    mem.set(key, snap)
    mem.invalidate(key)
    assert mem.get(key) is None

    fake = fakeredis.FakeRedis(decode_responses=True)
    rcache = RedisPolicyConfigCache(client=fake, ttl_seconds=60)
    rcache.set(key, snap)
    assert rcache.get(key) == snap
    assert fake.ttl(key) > 0
    fake.set(key, "{not-valid-json")
    assert rcache.get(key) is None
    assert fake.get(key) is None  # corrupt entry deleted immediately
    rcache.set(key, snap)
    rcache.invalidate(key)
    assert rcache.get(key) is None

    # Also verify decode_responses=False (bytes) path
    fake_bytes = fakeredis.FakeRedis(decode_responses=False)
    rcache_bytes = RedisPolicyConfigCache(client=fake_bytes, ttl_seconds=60)
    rcache_bytes.set(key, snap)
    assert isinstance(fake_bytes.get(key), bytes)
    assert rcache_bytes.get(key) == snap


def test_load_policy_snapshot_honors_hardcoded_caches_and_fails_closed() -> None:
    _, factory = _make_db()
    with factory() as db:
        pol = PolicyConfig(
            name="live-pol",
            is_active=True,
            second_face_confirmation_frames=6,
            medium_score_termination_threshold=4.0,
        )
        db.add(pol)
        db.commit()
        pol_id = pol.id

    db_calls = [0]

    def counting_get_db():
        db_calls[0] += 1
        return factory()

    cache = InMemoryPolicyConfigCache()

    # 1. Hardcoded mode makes zero DB calls and returns default_hardcoded()
    hard = load_policy_snapshot_for_session(
        counting_get_db, pol_id, cache=cache, use_hardcoded=True
    )
    assert hard == PolicySnapshot.default_hardcoded()
    assert db_calls[0] == 0

    # 2. Live mode loads once from DB and warms cache
    first = load_policy_snapshot_for_session(
        counting_get_db, pol_id, cache=cache, use_hardcoded=False
    )
    assert first.second_face_confirmation_frames == 6
    assert first.medium_score_termination_threshold == 4.0
    assert db_calls[0] == 1

    # 3. Second load hits cache with zero additional DB queries
    second = load_policy_snapshot_for_session(
        counting_get_db, pol_id, cache=cache, use_hardcoded=False
    )
    assert second == first
    assert db_calls[0] == 1

    # 4. Invalidation forces a fresh DB read
    invalidate_policy_cache_keys(cache, policy_ids=[pol_id], policy_names=["live-pol"])
    third = load_policy_snapshot_for_session(
        counting_get_db, pol_id, cache=cache, use_hardcoded=False
    )
    assert third == first
    assert db_calls[0] == 2

    # 5. Cache outage falls back cleanly to Postgres
    class _BrokenCache:
        def get(self, _key: str):
            raise RuntimeError("redis down")

        def set(self, _key: str, _snap: PolicySnapshot):
            raise RuntimeError("redis down")

        def invalidate(self, _key: str):
            raise RuntimeError("redis down")

    fallback = load_policy_snapshot_for_session(
        counting_get_db, pol_id, cache=_BrokenCache(), use_hardcoded=False
    )
    assert fallback == first
    assert db_calls[0] == 3

    # 6. Missing PolicyConfig fails closed with LookupError
    with pytest.raises(LookupError):
        load_policy_snapshot_for_session(
            counting_get_db, uuid.uuid4(), cache=cache, use_hardcoded=False
        )


def test_load_exemptions_and_enrollment_embedding_filters() -> None:
    _, factory = _make_db()
    now = datetime.now(timezone.utc)
    with factory() as db:
        p = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="u-1")
        other = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="u-2")
        db.add_all([p, other])
        db.flush()

        active_ex = AccommodationExemption(
            participant_id=p.id,
            exam_reference="exam-1",
            object_class="book",
            approved_by="admin",
            approval_reason="approved",
            effective_at=now - timedelta(hours=1),
            expires_at=now + timedelta(hours=1),
        )
        expired_ex = AccommodationExemption(
            participant_id=p.id,
            exam_reference="exam-1",
            object_class="cell phone",
            approved_by="admin",
            approval_reason="expired",
            effective_at=now - timedelta(hours=3),
            expires_at=now - timedelta(hours=1),
        )
        future_ex = AccommodationExemption(
            participant_id=p.id,
            exam_reference="exam-1",
            object_class="tv",
            approved_by="admin",
            approval_reason="future",
            effective_at=now + timedelta(hours=1),
        )
        other_exam_ex = AccommodationExemption(
            participant_id=p.id,
            exam_reference="exam-other",
            object_class="laptop",
            approved_by="admin",
            approval_reason="other",
            effective_at=now - timedelta(hours=1),
        )
        revoked_emb = EnrollmentReference(
            participant_id=p.id,
            storage_uri="s3://b/revoked.jpg",
            content_sha256="a" * 64,
            embedding=[0.9, 0.9],
            embedding_dimensions=2,
            model_name="dlib",
            enrolled_at=now - timedelta(minutes=1),
            revoked_at=now,
        )
        active_emb = EnrollmentReference(
            participant_id=p.id,
            storage_uri="s3://b/active.jpg",
            content_sha256="b" * 64,
            embedding=[0.1, 0.2, 0.3],
            embedding_dimensions=3,
            model_name="dlib",
            enrolled_at=now - timedelta(minutes=5),
        )
        db.add_all([active_ex, expired_ex, future_ex, other_exam_ex, revoked_emb, active_emb])
        db.commit()

        loaded_ex = load_exemptions_for_participant(
            db, p.id, exam_reference="exam-1", now=now
        )
        assert {e.id for e in loaded_ex} == {active_ex.id}

        loaded_emb = load_enrollment_embedding(db, p.id)
        assert loaded_emb == [0.1, 0.2, 0.3]
        assert load_enrollment_embedding(db, other.id) is None


def test_post_policy_invalidates_cache_and_ws_uses_live_policy_immutably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "false")

    _, factory = _make_db()
    lti = _lti_settings()
    orch = _orch_settings()
    cache = InMemoryPolicyConfigCache()
    now = datetime.now(timezone.utc)

    with factory() as db:
        student = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="stu-1")
        admin_part = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="adm-1")
        admin = AdminUser(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="adm-1",
            role=AdminRole.ADMIN,
        )
        db.add_all([student, admin_part, admin])
        db.flush()
        placeholder_pol = PolicyConfig(name="bootstrap", is_active=True)
        db.add(placeholder_pol)
        db.flush()
        admin_session = ExamSession(
            participant_id=admin_part.id,
            policy_config_id=placeholder_pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-live",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.ACTIVE,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add(admin_session)
        db.commit()
        student_id = student.id
        admin_part_id = admin_part.id
        admin_session_id = admin_session.id

    app = FastAPI()
    app.include_router(
        build_orchestration_router(
            _OrchestrationDeps(
                settings=orch,
                lti_settings=lti,
                get_db=lambda: factory(),
                evidence_store=InMemoryEvidenceStore(),
                live_ws_policy_wired=True,
                policy_cache=cache,
            )
        )
    )
    app.include_router(
        build_ws_router(
            _WsRouterDeps(
                settings=lti,
                get_db=lambda: factory(),
                event_buffer=TelemetryEventBuffer(maxlen=64),
                policy_cache=cache,
            )
        )
    )
    client = TestClient(app)
    admin_tok = issue_session_token(
        admin_part_id, admin_session_id, AppRole.ADMIN, settings=lti, now=now
    )

    # Create v1 with second_face_confirmation_frames=1 (different from hardcoded 3)
    r1 = client.post(
        "/admin/policy-config",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json={
            "name": "exam-live-pol",
            "is_active": True,
            "second_face_confirmation_frames": 1,
        },
    )
    assert r1.status_code == 201, r1.text
    assert r1.json()["active_in_live_ws"] is True
    v1_id = uuid.UUID(r1.json()["id"])

    # Pre-seed stale cache entries for v1 id and name; verify POST for a
    # new policy invalidates its own name/id keys immediately (on Postgres,
    # uq_policy_configs_active_name also permits retire_previous=True with
    # the same name; SQLite lacks postgresql_where so test retire_previous
    # separately against live Postgres).
    cache.set(policy_cache_key_for_id(v1_id), PolicySnapshot(second_face_confirmation_frames=9))
    cache.set(policy_cache_key_for_name("exam-live-pol-v2"), PolicySnapshot(second_face_confirmation_frames=9))

    r2 = client.post(
        "/admin/policy-config",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json={
            "name": "exam-live-pol-v2",
            "is_active": True,
            "second_face_confirmation_frames": 5,
        },
    )
    assert r2.status_code == 201, r2.text
    v2_id = uuid.UUID(r2.json()["id"])

    # New policy's name/id keys are invalidated immediately after commit;
    # v1's unrelated key is untouched.
    assert cache.get(policy_cache_key_for_name("exam-live-pol-v2")) is None
    assert cache.get(policy_cache_key_for_id(v2_id)) is None
    # Clear stale v1 entry so handshake loads real v1 from DB and warms cache
    invalidate_policy_cache_keys(cache, policy_ids=[v1_id], policy_names=["exam-live-pol"])
    assert cache.get(policy_cache_key_for_id(v1_id)) is None

    # Bind a student session to v1 and connect over /ws — must fire kill_switch on 1 frame!
    with factory() as db:
        sess = ExamSession(
            participant_id=student_id,
            policy_config_id=v1_id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-live",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.PENDING,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add(sess)
        db.commit()
        sess_id = sess.id

    tok = issue_session_token(student_id, sess_id, AppRole.LEARNER, settings=lti, now=now)
    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{tok}"]
    ) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"
        # Cache for v1 was warmed by the handshake
        assert cache.get(policy_cache_key_for_id(v1_id)) == PolicySnapshot(
            second_face_confirmation_frames=1
        )
        # Mutate cache to a stricter policy (9 frames) WHILE ws is open —
        # SessionContext must remain immutable at v1's confirmation_frames=1.
        cache.set(
            policy_cache_key_for_id(v1_id),
            PolicySnapshot(second_face_confirmation_frames=9),
        )
        ws.send_json(
            {
                "type": "telemetry_light",
                "session_id": str(sess_id),
                "captured_at": datetime.now(timezone.utc).isoformat(),
                "payload": {
                    "modality": "face_presence",
                    "face_count": 2,
                    "confidence": 0.99,
                    "bbox": [0.1, 0.1, 0.2, 0.2],
                },
            }
        )
        saw_kill = False
        for _ in range(5):
            msg = ws.receive_json()
            if msg["type"] == "kill_switch":
                assert msg["payload"]["reason"] == "second_person"
                saw_kill = True
                break
        assert saw_kill, "expected kill_switch after 1 frame under live v1 policy"


def test_ws_missing_policy_closes_4003_without_activating_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "false")

    from sqlalchemy import text as sa_text
    from starlette.websockets import WebSocketDisconnect

    from proctoring_engine.websocket.lease import InMemoryConnectionLeaseStore

    _, factory = _make_db()
    lti = _lti_settings()
    now = datetime.now(timezone.utc)
    missing_policy_id = uuid.uuid4()
    lease_store = InMemoryConnectionLeaseStore()

    with factory() as db:
        student = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="stu-miss")
        pol = PolicyConfig(name="temp-pol", is_active=True)
        db.add_all([student, pol])
        db.flush()
        sess = ExamSession(
            participant_id=student.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-miss",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.PENDING,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add(sess)
        db.commit()
        sess_id = sess.id
        student_id = student.id
        # Simulate orphaned policy_config_id (e.g. deleted row or corrupted ref)
        db.execute(sa_text("PRAGMA foreign_keys = OFF"))
        db.execute(
            sa_text("UPDATE exam_sessions SET policy_config_id = :pid WHERE id = :sid"),
            {"pid": missing_policy_id.hex, "sid": sess_id.hex},
        )
        db.commit()
        db.execute(sa_text("PRAGMA foreign_keys = ON"))

    app = FastAPI()
    app.include_router(
        build_ws_router(
            _WsRouterDeps(
                settings=lti,
                get_db=lambda: factory(),
                event_buffer=TelemetryEventBuffer(maxlen=16),
                lease_store=lease_store,
                policy_cache=InMemoryPolicyConfigCache(),
            )
        )
    )
    client = TestClient(app)
    tok = issue_session_token(student_id, sess_id, AppRole.LEARNER, settings=lti, now=now)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{tok}"]
        ) as ws:
            ws.receive_json()

    assert exc_info.value.code == 4003
    assert "Policy configuration not found" in (exc_info.value.reason or "")

    # Session must NOT be stuck in ACTIVE, and lease must be released
    with factory() as db:
        reloaded = db.query(ExamSession).filter_by(id=sess_id).one()
        assert reloaded.status == SessionStatus.PENDING
    import asyncio as _asyncio

    assert _asyncio.run(lease_store.acquire(str(sess_id), "probe")) is True


def test_post_policy_invalidates_superseded_previous_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers the ``superseded_previous_id is not None`` invalidation branch."""
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "false")

    from proctoring_engine.orchestration import _routes as orch_routes_mod
    from proctoring_engine.orchestration._admin_service import PolicyVersionResult

    _, factory = _make_db()
    lti = _lti_settings()
    orch = _orch_settings()
    cache = InMemoryPolicyConfigCache()
    now = datetime.now(timezone.utc)
    prev_id = uuid.uuid4()

    with factory() as db:
        pol = PolicyConfig(name="sup-pol", is_active=True)
        adm_part = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="adm-s")
        adm = AdminUser(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="adm-s",
            role=AdminRole.ADMIN,
        )
        db.add_all([pol, adm_part, adm])
        db.flush()
        sess = ExamSession(
            participant_id=adm_part.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-s",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.ACTIVE,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add(sess)
        db.commit()
        adm_part_id = adm_part.id
        sess_id = sess.id

    cache.set(policy_cache_key_for_id(prev_id), PolicySnapshot(second_face_confirmation_frames=8))
    cache.set(policy_cache_key_for_name("sup-pol"), PolicySnapshot(second_face_confirmation_frames=8))

    orig_create = orch_routes_mod.create_policy_version

    def _stub_create(db, *, request, created_by, now):
        res = orig_create(db, request=request, created_by=created_by, now=now)
        return PolicyVersionResult(
            new_policy=res.new_policy,
            superseded_previous_id=prev_id,
        )

    monkeypatch.setattr(orch_routes_mod, "create_policy_version", _stub_create)

    app = FastAPI()
    app.include_router(
        build_orchestration_router(
            _OrchestrationDeps(
                settings=orch,
                lti_settings=lti,
                get_db=lambda: factory(),
                evidence_store=InMemoryEvidenceStore(),
                live_ws_policy_wired=True,
                policy_cache=cache,
            )
        )
    )
    client = TestClient(app)
    tok = issue_session_token(adm_part_id, sess_id, AppRole.ADMIN, settings=lti, now=now)
    resp = client.post(
        "/admin/policy-config",
        headers={"Authorization": f"Bearer {tok}"},
        json={"name": "sup-pol-v2", "is_active": True},
    )
    assert resp.status_code == 201, resp.text
    assert cache.get(policy_cache_key_for_id(prev_id)) is None
    assert cache.get(policy_cache_key_for_name("sup-pol-v2")) is None
