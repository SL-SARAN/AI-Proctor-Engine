"""Tests for Step C: SessionAggregator persistence & reconnect rehydration."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timedelta, timezone

import fakeredis
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from proctoring_engine.fusion.aggregator import (
    PolicySnapshot,
    RULE_GAZE_AWAY_FREQUENCY,
    RULE_IDENTITY_CHECK_UNAVAILABLE,
    RULE_IDENTITY_MISMATCH,
    RULE_SECOND_PERSON,
    SessionAggregator,
    SessionContext,
)
from proctoring_engine.fusion.state_store import (
    DEFAULT_AGG_STATE_KEY_PREFIX,
    DEFAULT_AGG_STATE_TTL_SECONDS,
    InMemoryAggregatorStateStore,
    RedisAggregatorStateStore,
    clear_termination_flags_for_reinstate,
    rehydrate_snapshot_from_db,
)
from proctoring_engine.inference._types import (
    BrowserEventResult,
    ConfidenceInterval,
    FacePresenceResult,
    HeadPoseGazeResult,
    IdentityMatchResult,
    LivenessResult,
)
from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.lti.session_token import issue_session_token
from proctoring_engine.models import (
    Base,
    ExamSession,
    Flag,
    FlagSeverity,
    LivenessAction,
    Participant,
    PolicyConfig,
    SessionStatus,
    TelemetryEvent,
    TelemetryModality,
)
from proctoring_engine.orchestration._frame_dispatcher import (
    FrameDispatcher,
    FrameDispatcherConfig,
    _captured_at_ms,
)
from proctoring_engine.websocket import (
    TelemetryEventBuffer,
    build_ws_router,
)
from proctoring_engine.websocket.routes import _WsRouterDeps


NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)


def _policy(**overrides) -> PolicySnapshot:
    defaults = dict(
        terminate_on_second_face=True,
        second_face_confirmation_frames=3,
        gaze_min_duration_ms=800,
        gaze_window_seconds=300,
        gaze_warning_limit=2,
        gaze_termination_limit=5,
        medium_score_termination_threshold=10.0,
        liveness_check_enabled=True,
        liveness_check_action=LivenessAction.MEDIUM_ACCUMULATE,
        liveness_confirmation_frames=3,
        identity_similarity_threshold=0.6,
        identity_confirmation_frames=3,
    )
    defaults.update(overrides)
    return PolicySnapshot(**defaults)


def _context(session_id: uuid.UUID | None = None) -> SessionContext:
    return SessionContext(
        exam_session_id=session_id or uuid.uuid4(),
        participant_id=uuid.uuid4(),
        exam_reference="exam-1",
        policy_config_id=uuid.uuid4(),
    )


def _ci(score: float = 0.9) -> ConfidenceInterval:
    return ConfidenceInterval(lower=score, score=score, upper=score)


# ---------------------------------------------------------------------------
# Snapshot round-trip & duplicate attribute cleanup
# ---------------------------------------------------------------------------


def test_aggregator_snapshot_round_trips_every_mutable_field() -> None:
    policy = _policy()
    ctx = _context()
    agg = SessionAggregator(policy=policy, context=ctx)

    # Second-person partial streak (2 of 3 frames)
    sp_ids = [uuid.uuid4(), uuid.uuid4()]
    for eid in sp_ids:
        agg.process_face_presence(
            FacePresenceResult(
                modality="face",
                event_type="second_person",
                confidence=_ci(0.92),
                face_count=2,
            ),
            telemetry_event_id=eid,
        )

    # Gaze: one completed off-screen event + one active off-screen streak
    base_ms = int(NOW.timestamp() * 1000)
    g1, g2, g3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    agg.process_gaze(
        HeadPoseGazeResult(modality="gaze", event_type="off_screen", confidence=_ci(0.8), off_screen=True),
        telemetry_event_id=g1,
        frame_timestamp_ms=base_ms,
    )
    agg.process_gaze(
        HeadPoseGazeResult(modality="gaze", event_type="on_screen", confidence=_ci(0.8), off_screen=False),
        telemetry_event_id=g2,
        frame_timestamp_ms=base_ms + 1000,
    )
    agg.process_gaze(
        HeadPoseGazeResult(modality="gaze", event_type="off_screen", confidence=_ci(0.8), off_screen=True),
        telemetry_event_id=g3,
        frame_timestamp_ms=base_ms + 2000,
    )

    # Accumulated score via browser blur
    agg.process_browser_event(
        BrowserEventResult(modality="browser", event_type="blur", confidence=_ci(1.0)),
        telemetry_event_id=uuid.uuid4(),
    )

    # Liveness partial spoof window (2 of 3)
    for _ in range(2):
        agg.process_liveness(
            LivenessResult(modality="face", event_type="spoof", confidence=_ci(0.75), is_real=False),
            telemetry_event_id=uuid.uuid4(),
        )

    # Identity mismatch partial window (2 of 3)
    for _ in range(2):
        agg.process_identity_match(
            IdentityMatchResult(modality="identity", event_type="mismatch", confidence=_ci(0.3), similarity=0.3),
            telemetry_event_id=uuid.uuid4(),
        )

    # Identity unavailable fired once
    assert len(agg.process_identity_check_unavailable()) == 1
    assert agg.identity_unavailable_fired is True
    assert agg.process_identity_check_unavailable() == []

    # Round-trip through JSON to guarantee pure JSON-serializability
    raw = json.dumps(agg.to_snapshot())
    restored = SessionAggregator(policy=policy, context=ctx)
    restored.from_snapshot(json.loads(raw))

    assert restored.accumulated_score == agg.accumulated_score == 1.0
    assert restored.consecutive_second_person_frames == 2
    assert restored.gaze_away_count_in_window == 1
    assert restored.liveness_spoof_run_length == 2
    assert restored.identity_unavailable_fired is True
    assert restored.to_snapshot() == agg.to_snapshot()

    # Next single frame completes each streak/window after reconnect!
    sp_out = restored.process_face_presence(
        FacePresenceResult(
            modality="face",
            event_type="second_person",
            confidence=_ci(0.95),
            face_count=2,
        ),
        telemetry_event_id=uuid.uuid4(),
    )
    assert len(sp_out) == 1
    assert sp_out[0].rule_code == RULE_SECOND_PERSON
    assert sp_out[0].triggered_termination is True

    # Next spoof frame completes liveness window (3 of 3)
    liv_out = restored.process_liveness(
        LivenessResult(modality="face", event_type="spoof", confidence=_ci(0.72), is_real=False),
        telemetry_event_id=uuid.uuid4(),
    )
    assert len(liv_out) == 1
    assert liv_out[0].rule_code == "liveness_check_failed"
    assert restored.accumulated_score == 2.0

    # Next mismatch frame completes identity window (3 of 3)
    id_out = restored.process_identity_match(
        IdentityMatchResult(modality="identity", event_type="mismatch", confidence=_ci(0.25), similarity=0.25),
        telemetry_event_id=uuid.uuid4(),
    )
    assert len(id_out) == 1
    assert id_out[0].rule_code == RULE_IDENTITY_MISMATCH
    assert id_out[0].triggered_termination is True

    # Closing the active gaze streak started BEFORE reconnect succeeds!
    gaze_out = restored.process_gaze(
        HeadPoseGazeResult(modality="gaze", event_type="on_screen", confidence=_ci(0.9), off_screen=False),
        telemetry_event_id=uuid.uuid4(),
        frame_timestamp_ms=base_ms + 3500,
    )
    assert restored.gaze_away_count_in_window == 2
    assert any(d.rule_code == RULE_GAZE_AWAY_FREQUENCY for d in gaze_out)

    # Re-calling identity_check_unavailable stays suppressed after reconnect
    assert restored.process_identity_check_unavailable() == []


def test_gaze_timestamp_uses_utc_wall_clock_fallback() -> None:
    before_ms = int(time.time() * 1000)
    ts_ms = _captured_at_ms(object())
    after_ms = int(time.time() * 1000)
    assert before_ms <= ts_ms <= after_ms


def test_from_snapshot_ignores_corrupt_entries() -> None:
    agg = SessionAggregator(
        policy=_policy(liveness_confirmation_frames=2, identity_confirmation_frames=2),
        context=_context(),
    )
    e1, e2, e3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    agg.from_snapshot(
        {
            "accumulated_score": float("nan"),
            "consecutive_second_person_frames": True,  # bool must not become 1
            "second_person_fired": "false",  # string must not become True
            "second_person_event_ids": ["not-a-uuid", e1],
            "gaze_away_events": [
                {"bad": "entry"},
                {"started_at_ms": 2000, "ended_at_ms": 3000, "contributing_event_ids": []},
                {"started_at_ms": 500, "ended_at_ms": 1000, "contributing_event_ids": []},
                {"started_at_ms": True, "ended_at_ms": 4000, "contributing_event_ids": []},
            ],
            "liveness_window": [
                {"is_real": "false", "lower": 0.2, "score": 0.2, "upper": 0.2, "event_id": e1},
                {"is_real": False, "lower": 0.1, "score": 0.1, "upper": 0.1, "event_id": e1},
                {"is_real": True, "lower": float("nan"), "score": float("nan"), "upper": 0.9, "event_id": e2},
                {"is_real": False, "lower": 0.3, "score": 0.3, "upper": 0.3, "event_id": e3},
            ],
            "identity_window": [
                {"similarity": float("inf"), "event_id": e1},
                {"similarity": 0.2, "lower": 0.2, "score": 0.2, "upper": 0.2, "event_id": e1},
                {"similarity": 0.3, "lower": 0.3, "score": 0.3, "upper": 0.3, "event_id": e2},
                {"similarity": 0.4, "lower": 0.4, "score": 0.4, "upper": 0.4, "event_id": e3},
            ],
        }
    )
    assert agg.accumulated_score == 0.0
    assert agg.consecutive_second_person_frames == 0
    assert agg.second_person_fired is False
    assert len(agg._second_person_event_ids) == 1
    # Sorted chronologically by (ended_at_ms, started_at_ms)
    assert [ev.ended_at_ms for ev in agg._gaze_away_events] == [1000, 3000]
    # Trimmed to policy confirmation_frames=2 (newest valid entries kept)
    assert len(agg._liveness_window) == 2
    assert len(agg._liveness_event_ids_window) == 2
    assert str(agg._liveness_event_ids_window[-1]) == e3
    assert len(agg._identity_window) == 2
    assert len(agg._identity_event_ids_window) == 2
    assert str(agg._identity_event_ids_window[-1]) == e3

    # Also confirm inf does not become accumulated_score=inf
    agg.from_snapshot({"accumulated_score": float("inf")})
    assert agg.accumulated_score == 0.0


# ---------------------------------------------------------------------------
# Redis & InMemory AggregatorStateStore
# ---------------------------------------------------------------------------


def test_inmemory_agg_state_store_ttl() -> None:
    clock_now = [1000.0]
    store = InMemoryAggregatorStateStore(ttl_seconds=60, clock=lambda: clock_now[0])
    store.save("s1", {"version": 1, "accumulated_score": 3.5})
    assert store.load("s1") == {"version": 1, "accumulated_score": 3.5}

    clock_now[0] = 1059.0
    assert store.load("s1") is not None

    clock_now[0] = 1061.0
    assert store.load("s1") is None


def test_redis_agg_state_store_key_ttl_and_corrupt_json() -> None:
    server = fakeredis.FakeServer()
    client_a = fakeredis.FakeRedis(server=server, decode_responses=True)
    client_b = fakeredis.FakeRedis(server=server, decode_responses=True)
    store_a = RedisAggregatorStateStore(client=client_a)
    store_b = RedisAggregatorStateStore(client=client_b)

    sid = str(uuid.uuid4())
    key = f"{DEFAULT_AGG_STATE_KEY_PREFIX}:{sid}"
    snap = {"version": 1, "accumulated_score": 4.0, "second_person_fired": True}

    store_a.save(sid, snap)
    ttl = client_a.ttl(key)
    assert DEFAULT_AGG_STATE_TTL_SECONDS - 5 <= ttl <= DEFAULT_AGG_STATE_TTL_SECONDS
    assert store_b.load(sid) == snap

    # Corrupt payload, non-dict JSON, and bad UTF-8 bytes are ignored cleanly
    client_a.set(key, "{not-valid-json")
    assert store_b.load(sid) is None
    client_a.set(key, "[1,2,3]")
    assert store_b.load(sid) is None

    raw_bytes_client = fakeredis.FakeRedis(server=server, decode_responses=False)
    bytes_store = RedisAggregatorStateStore(client=raw_bytes_client)
    raw_bytes_client.set(key, b"\xff\xfe")
    assert bytes_store.load(sid) is None

    # NaN is rejected at save time (allow_nan=False)
    with pytest.raises(ValueError):
        store_a.save(sid, {"accumulated_score": float("nan")})


# ---------------------------------------------------------------------------
# Postgres / DB fallback reconstruction
# ---------------------------------------------------------------------------


def _make_sqlite_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def test_rehydrate_snapshot_from_db_reconstructs_scores_streaks_and_flags() -> None:
    _, factory = _make_sqlite_db()
    now_dt = datetime.now(timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)

    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="student-1",
        )
        policy_row = PolicyConfig(name="pol-1", is_active=True)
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
            accumulated_medium_score=6.5,
        )
        db.add(session)
        db.flush()

        # Trailing 2-frame second_person streak (after an earlier one_face reset)
        db.add_all([
            TelemetryEvent(
                exam_session_id=session.id,
                modality=TelemetryModality.FACE,
                event_type="second_person",
                occurred_at=now_dt - timedelta(seconds=30),
                received_at=now_dt - timedelta(seconds=30),
                confidence=0.9,
            ),
            TelemetryEvent(
                exam_session_id=session.id,
                modality=TelemetryModality.FACE,
                event_type="one_face",
                occurred_at=now_dt - timedelta(seconds=20),
                received_at=now_dt - timedelta(seconds=20),
                confidence=0.95,
            ),
            TelemetryEvent(
                exam_session_id=session.id,
                modality=TelemetryModality.FACE,
                event_type="second_person",
                occurred_at=now_dt - timedelta(seconds=5),
                received_at=now_dt - timedelta(seconds=5),
                confidence=0.91,
            ),
            TelemetryEvent(
                exam_session_id=session.id,
                modality=TelemetryModality.FACE,
                event_type="second_person",
                occurred_at=now_dt - timedelta(seconds=4),
                received_at=now_dt - timedelta(seconds=4),
                confidence=0.93,
            ),
            # 1 in-window GAZE event + 1 stale GAZE event outside 300s window
            TelemetryEvent(
                exam_session_id=session.id,
                modality=TelemetryModality.GAZE,
                event_type="off_screen",
                occurred_at=now_dt - timedelta(seconds=600),
                received_at=now_dt - timedelta(seconds=600),
                confidence=0.8,
            ),
            TelemetryEvent(
                exam_session_id=session.id,
                modality=TelemetryModality.GAZE,
                event_type="off_screen",
                occurred_at=now_dt - timedelta(seconds=60),
                received_at=now_dt - timedelta(seconds=60),
                confidence=0.85,
            ),
        ])

        # Persisted flags: gaze warning (count=3), identity_check_unavailable
        db.add_all([
            Flag(
                exam_session_id=session.id,
                policy_config_id=policy_row.id,
                rule_code=RULE_GAZE_AWAY_FREQUENCY,
                severity=FlagSeverity.MEDIUM,
                confidence_score=0.8,
                confidence_lower=0.8,
                confidence_upper=0.8,
                detail={"gaze_away_count": 3},
                created_at=now_dt - timedelta(seconds=30),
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
        ])
        db.commit()

        snap = rehydrate_snapshot_from_db(
            db, session, policy=_policy(gaze_window_seconds=300), now_ms=now_ms
        )

    assert snap["accumulated_score"] == 6.5
    assert snap["consecutive_second_person_frames"] == 2
    assert len(snap["second_person_event_ids"]) == 2
    assert snap["second_person_fired"] is False
    # Padded up to flag's gaze_away_count=3 (1 real TE + 2 floor entries)
    assert len(snap["gaze_away_events"]) == 3
    assert snap["identity_unavailable_fired"] is True


def test_clear_termination_flags_for_reinstate() -> None:
    snap = {
        "version": 1,
        "accumulated_score": 5.0,
        "second_person_fired": True,
        "consecutive_second_person_frames": 3,
        "second_person_event_ids": [str(uuid.uuid4())],
        "gaze_termination_fired": True,
        "gaze_off_start_ms": 1234,
        "gaze_off_event_ids": [str(uuid.uuid4())],
        "gaze_away_events": [{"started_at_ms": 1, "ended_at_ms": 2, "contributing_event_ids": []}],
        "identity_mismatch_fired": True,
        "identity_window": [{"similarity": 0.1, "event_id": str(uuid.uuid4())}],
        "identity_unavailable_fired": True,
    }
    cleared = clear_termination_flags_for_reinstate(snap, reinstate_id="rev-1")
    assert cleared["second_person_fired"] is False
    assert cleared["consecutive_second_person_frames"] == 0
    assert cleared["second_person_event_ids"] == []
    assert cleared["gaze_termination_fired"] is False
    assert cleared["gaze_off_start_ms"] is None
    assert cleared["gaze_off_event_ids"] == []
    assert cleared["gaze_away_events"] == []
    assert cleared["identity_mismatch_fired"] is False
    assert cleared["identity_window"] == []
    assert cleared["last_reinstate_id"] == "rev-1"
    # Preserved across reinstate
    assert cleared["accumulated_score"] == 5.0
    assert cleared["identity_unavailable_fired"] is True


# ---------------------------------------------------------------------------
# FrameDispatcher persistence & WebSocket reconnect E2E
# ---------------------------------------------------------------------------


def test_frame_dispatcher_suppresses_duplicate_identity_unavailable_on_reconnect() -> None:
    store = InMemoryAggregatorStateStore()
    ctx = _context()
    policy = _policy()

    d1 = FrameDispatcher(
        config=FrameDispatcherConfig(
            policy_snapshot=policy,
            context=ctx,
            identity_backend_unavailable=True,
            state_store=store,
        ),
        event_buffer=TelemetryEventBuffer(maxlen=16),
    )
    d1.start()
    try:
        item = d1.flag_decisions.get(timeout=1.0)
        assert item.decision.rule_code == RULE_IDENTITY_CHECK_UNAVAILABLE
    finally:
        d1.stop()

    saved = store.load(str(ctx.exam_session_id))
    assert saved is not None
    assert saved["identity_unavailable_fired"] is True

    # Reconnect with saved snapshot — must NOT emit duplicate flag
    d2 = FrameDispatcher(
        config=FrameDispatcherConfig(
            policy_snapshot=policy,
            context=ctx,
            identity_backend_unavailable=True,
            state_store=store,
            initial_snapshot=saved,
        ),
        event_buffer=TelemetryEventBuffer(maxlen=16),
    )
    d2.start()
    try:
        time.sleep(0.1)
    finally:
        d2.stop()
    assert d2.flag_decisions.qsize() == 0


def test_ws_reconnect_falls_back_to_db_when_hot_store_raises() -> None:
    class _FailingLoadStore(InMemoryAggregatorStateStore):
        def load(self, session_id: str):
            raise ConnectionError("simulated Redis outage")

    store = _FailingLoadStore()
    settings = LtiSettings(
        tool_client_id="client-id",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )
    _, factory = _make_sqlite_db()
    now_dt = datetime.now(timezone.utc)
    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="ws-outage-student",
        )
        policy_row = PolicyConfig(name="pol-outage", is_active=True)
        db.add_all([participant, policy_row])
        db.flush()
        exam_session = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy_row.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.ACTIVE,
            consent_recorded_at=now_dt,
            started_at=now_dt,
            accumulated_medium_score=4.0,
        )
        db.add(exam_session)
        db.commit()
        pid, sid = participant.id, exam_session.id

    token = issue_session_token(
        pid, sid, AppRole.LEARNER, settings=settings, now=now_dt
    )
    deps = _WsRouterDeps(
        settings=settings,
        get_db=lambda: factory(),
        event_buffer=TelemetryEventBuffer(maxlen=64),
        heartbeat_interval_seconds=300.0,
        heartbeat_timeout_seconds=300.0,
        agg_state_store=store,
    )
    app = FastAPI()
    app.include_router(build_ws_router(deps))
    client = TestClient(app)

    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{token}"]
    ) as ws:
        assert ws.receive_json()["type"] == "session_ready"
        ws.send_json(
            {
                "type": "browser_event",
                "session_id": str(sid),
                "captured_at": now_dt.isoformat(),
                "payload": {"event_type": "blur"},
            }
        )
        assert ws.receive_json()["type"] == "ack"
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            raw = store._entries.get(str(sid))
            if raw and json.loads(raw[0]).get("accumulated_score", 0.0) >= 5.0:
                break
            time.sleep(0.05)

    saved = InMemoryAggregatorStateStore.load(store, str(sid))
    assert saved is not None
    assert saved["accumulated_score"] == 5.0


def test_reinstated_reconnect_preserves_last_reinstate_id_and_new_streak() -> None:
    """After a REINSTATED session clears stale termination state once for an
    OVERTURNED review, subsequent state-changing events MUST keep
    ``last_reinstate_id`` in Redis so a second Wi-Fi blip does NOT wipe a
    new second_person streak.
    """
    from proctoring_engine.models import ProctorReview, ReviewDecision

    server = fakeredis.FakeServer()
    redis_client = fakeredis.FakeRedis(server=server, decode_responses=True)
    agg_store = RedisAggregatorStateStore(client=redis_client)

    settings = LtiSettings(
        tool_client_id="client-id",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )
    _, factory = _make_sqlite_db()
    now_dt = datetime.now(timezone.utc)
    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="ws-reinstate-student",
        )
        policy_row = PolicyConfig(name="pol-reinstate", is_active=True)
        db.add_all([participant, policy_row])
        db.flush()
        exam_session = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy_row.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.REINSTATED,
            consent_recorded_at=now_dt,
            started_at=now_dt,
        )
        db.add(exam_session)
        db.flush()
        flag = Flag(
            exam_session_id=exam_session.id,
            policy_config_id=policy_row.id,
            rule_code=RULE_SECOND_PERSON,
            severity=FlagSeverity.CRITICAL,
            confidence_score=0.95,
            confidence_lower=0.9,
            confidence_upper=0.99,
            triggered_termination=True,
            detail={},
            created_at=now_dt - timedelta(seconds=60),
        )
        db.add(flag)
        db.flush()
        review = ProctorReview(
            flag_id=flag.id,
            reviewer_reference="proctor-1",
            decision=ReviewDecision.OVERTURNED,
            created_at=now_dt - timedelta(seconds=30),
        )
        db.add(review)
        db.commit()
        pid, sid, rid = participant.id, exam_session.id, str(review.id)

    # Seed stale pre-reinstate Redis snapshot (must be cleared on 1st connect)
    agg_store.save(
        str(sid),
        {
            "version": 1,
            "accumulated_score": 2.0,
            "second_person_fired": True,
            "consecutive_second_person_frames": 3,
            "second_person_event_ids": [str(uuid.uuid4())],
            "gaze_termination_fired": True,
            "gaze_away_events": [{"started_at_ms": 1, "ended_at_ms": 2, "contributing_event_ids": []}],
        },
    )

    token = issue_session_token(
        pid, sid, AppRole.LEARNER, settings=settings, now=now_dt
    )
    deps = _WsRouterDeps(
        settings=settings,
        get_db=lambda: factory(),
        event_buffer=TelemetryEventBuffer(maxlen=64),
        heartbeat_interval_seconds=300.0,
        heartbeat_timeout_seconds=300.0,
        agg_state_store=agg_store,
    )
    app = FastAPI()
    app.include_router(build_ws_router(deps))
    client = TestClient(app)

    # Connect #1: clears old termination state once, stamps last_reinstate_id,
    # then sends 1 new second_person frame.
    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{token}"]
    ) as ws1:
        assert ws1.receive_json()["type"] == "session_ready"
        ws1.send_json(
            {
                "type": "telemetry_light",
                "session_id": str(sid),
                "captured_at": now_dt.isoformat(),
                "payload": {
                    "modality": "face_presence",
                    "face_count": 2,
                    "confidence": 0.9,
                },
            }
        )
        assert ws1.receive_json()["type"] == "ack"
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = agg_store.load(str(sid))
            if snap and snap.get("consecutive_second_person_frames") == 1:
                break
            time.sleep(0.05)

    snap1 = agg_store.load(str(sid))
    assert snap1 is not None
    assert snap1["second_person_fired"] is False
    assert snap1["gaze_termination_fired"] is False
    assert snap1["gaze_away_events"] == []
    assert snap1["accumulated_score"] == 2.0
    assert snap1["consecutive_second_person_frames"] == 1
    assert snap1["last_reinstate_id"] == rid

    # Connect #2 (Wi-Fi blip while still REINSTATED): sends a 2nd frame —
    # must advance streak 1 -> 2, NOT reset to 1!
    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{token}"]
    ) as ws2:
        assert ws2.receive_json()["type"] == "session_ready"
        ws2.send_json(
            {
                "type": "telemetry_light",
                "session_id": str(sid),
                "captured_at": now_dt.isoformat(),
                "payload": {
                    "modality": "face_presence",
                    "face_count": 2,
                    "confidence": 0.92,
                },
            }
        )
        assert ws2.receive_json()["type"] == "ack"
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = agg_store.load(str(sid))
            if snap and snap.get("consecutive_second_person_frames") == 2:
                break
            time.sleep(0.05)

    snap2 = agg_store.load(str(sid))
    assert snap2 is not None
    assert snap2["consecutive_second_person_frames"] == 2
    assert snap2["last_reinstate_id"] == rid


def test_ws_reconnect_rehydrates_from_redis_and_falls_back_to_db_on_flush() -> None:
    server = fakeredis.FakeServer()
    redis_client = fakeredis.FakeRedis(server=server, decode_responses=True)
    agg_store = RedisAggregatorStateStore(client=redis_client)

    settings = LtiSettings(
        tool_client_id="client-id",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )
    _, factory = _make_sqlite_db()
    now_dt = datetime.now(timezone.utc)
    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference="ws-rehydrate-student",
        )
        policy_row = PolicyConfig(name="pol-ws", is_active=True)
        db.add_all([participant, policy_row])
        db.flush()
        exam_session = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy_row.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.PENDING,
            consent_recorded_at=now_dt,
            started_at=now_dt,
        )
        db.add(exam_session)
        db.commit()
        pid, sid = participant.id, exam_session.id

    token = issue_session_token(
        pid, sid, AppRole.LEARNER, settings=settings, now=now_dt
    )

    deps = _WsRouterDeps(
        settings=settings,
        get_db=lambda: factory(),
        event_buffer=TelemetryEventBuffer(maxlen=64),
        heartbeat_interval_seconds=300.0,
        heartbeat_timeout_seconds=300.0,
        agg_state_store=agg_store,
    )
    app = FastAPI()
    app.include_router(build_ws_router(deps))
    client = TestClient(app)

    # First connection sends 2 blur browser events (accumulated_score -> 2.0)
    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{token}"]
    ) as ws:
        assert ws.receive_json()["type"] == "session_ready"
        for _ in range(2):
            ws.send_json(
                {
                    "type": "browser_event",
                    "session_id": str(sid),
                    "captured_at": now_dt.isoformat(),
                    "payload": {"event_type": "blur"},
                }
            )
            assert ws.receive_json()["type"] == "ack"
        # Wait briefly for background FrameDispatcher to persist snapshot to Redis
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = agg_store.load(str(sid))
            if snap is not None and snap.get("accumulated_score", 0.0) >= 2.0:
                break
            time.sleep(0.05)

    snap = agg_store.load(str(sid))
    assert snap is not None
    assert snap["accumulated_score"] == 2.0

    # Verify DB fallback works when Redis is completely flushed
    redis_client.flushall()
    assert agg_store.load(str(sid)) is None

    with factory() as db:
        row = db.get(ExamSession, sid)
        assert row is not None
        assert float(row.accumulated_medium_score) == 2.0

    # Reconnect after Redis wipe — cache should be re-warmed from Postgres!
    with client.websocket_connect(
        "/ws", subprotocols=["proctoring-v1", f"proctoring-v1.{token}"]
    ) as ws2:
        assert ws2.receive_json()["type"] == "session_ready"
        ws2.send_json(
            {
                "type": "browser_event",
                "session_id": str(sid),
                "captured_at": now_dt.isoformat(),
                "payload": {"event_type": "blur"},
            }
        )
        assert ws2.receive_json()["type"] == "ack"
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            rewarmed = agg_store.load(str(sid))
            if rewarmed is not None and rewarmed.get("accumulated_score", 0.0) >= 3.0:
                break
            time.sleep(0.05)

    rewarmed = agg_store.load(str(sid))
    assert rewarmed is not None
    assert rewarmed["accumulated_score"] == 3.0
