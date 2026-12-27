"""Tests for Layer 1 WebSocket connection leases and pong-driven heartbeats."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time
import uuid

import fakeredis
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.websockets import WebSocketDisconnect

from proctoring_engine.lti.config import LtiSettings
from proctoring_engine.lti.roles import AppRole
from proctoring_engine.lti.session_token import issue_session_token
from proctoring_engine.models import (
    Base,
    ExamSession,
    Participant,
    PolicyConfig,
    SessionStatus,
)
from proctoring_engine.websocket import (
    DEFAULT_LEASE_KEY_PREFIX,
    InMemoryConnectionLeaseStore,
    RedisConnectionLeaseStore,
    TelemetryEventBuffer,
    WS_CLOSE_HEARTBEAT_TIMEOUT,
    WS_CLOSE_SESSION_ALREADY_CONNECTED,
    build_ws_router,
)
from proctoring_engine.websocket.routes import _WsRouterDeps


NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)


def _subprotocols_for(token: str) -> list[str]:
    return ["proctoring-v1", f"proctoring-v1.{token}"]


def _make_settings() -> LtiSettings:
    return LtiSettings(
        tool_client_id="client-id",
        launch_url="http://localhost:8000/lti/launch",
        session_token_secret="s" * 40,
    )


def _make_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    return engine, factory


def _seed_session(factory, *, status: SessionStatus = SessionStatus.PENDING):
    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=f"student-{uuid.uuid4()}",
        )
        policy = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
        db.add_all([participant, policy])
        db.flush()
        exam_session = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="course-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=status,
            consent_recorded_at=NOW,
            started_at=NOW,
        )
        db.add(exam_session)
        db.commit()
        return participant.id, exam_session.id


def _envelope(msg_type: str, payload: dict, *, session_id: str) -> dict:
    return {
        "type": msg_type,
        "session_id": session_id,
        "captured_at": NOW.isoformat(),
        "payload": payload,
    }


# ---------------------------------------------------------------------------
# InMemoryConnectionLeaseStore unit tests
# ---------------------------------------------------------------------------


async def test_inmemory_lease_acquire_renew_release() -> None:
    clock_now = [100.0]
    store = InMemoryConnectionLeaseStore(
        ttl_seconds=15, clock=lambda: clock_now[0]
    )

    assert await store.acquire("sess-1", "conn-a") is True
    assert await store.acquire("sess-1", "conn-b") is False

    # Wrong owner cannot renew or release
    assert await store.renew("sess-1", "conn-b") is False
    assert await store.release("sess-1", "conn-b") is False

    # Owner renews before expiry
    clock_now[0] = 110.0
    assert await store.renew("sess-1", "conn-a") is True

    # Still held at t=120 because renew pushed expiry to t=125
    clock_now[0] = 120.0
    assert await store.acquire("sess-1", "conn-b") is False

    # Expires at t=125; conn-b takes over
    clock_now[0] = 125.0
    assert await store.acquire("sess-1", "conn-b") is True

    # Dying old socket cannot renew or delete conn-b's lease
    assert await store.renew("sess-1", "conn-a") is False
    assert await store.release("sess-1", "conn-a") is False

    # conn-b can release cleanly
    assert await store.release("sess-1", "conn-b") is True
    assert await store.acquire("sess-1", "conn-c") is True


# ---------------------------------------------------------------------------
# RedisConnectionLeaseStore unit tests (fakeredis[lua])
# ---------------------------------------------------------------------------


async def test_redis_lease_cross_replica_and_lua_guards() -> None:
    server = fakeredis.FakeServer()
    client_a = fakeredis.FakeAsyncRedis(server=server)
    client_b = fakeredis.FakeAsyncRedis(server=server)
    store_a = RedisConnectionLeaseStore(client=client_a, ttl_seconds=15)
    store_b = RedisConnectionLeaseStore(client=client_b, ttl_seconds=15)

    session_id = str(uuid.uuid4())
    key = f"{DEFAULT_LEASE_KEY_PREFIX}:{session_id}"

    # Replica A acquires
    assert await store_a.acquire(session_id, "conn-a") is True
    assert await client_a.get(key) == b"conn-a"
    ttl = await client_a.ttl(key)
    assert 0 < ttl <= 15

    # Replica B cannot acquire while A holds it
    assert await store_b.acquire(session_id, "conn-b") is False

    # Replica B cannot renew or release A's lease
    assert await store_b.renew(session_id, "conn-b") is False
    assert await store_b.release(session_id, "conn-b") is False
    assert await client_a.get(key) == b"conn-a"

    # Replica A renews (verify TTL is actually extended) and releases
    await client_a.expire(key, 3)
    ttl_before = await client_a.ttl(key)
    assert ttl_before <= 3
    assert await store_a.renew(session_id, "conn-a") is True
    ttl_after = await client_a.ttl(key)
    assert ttl_after > ttl_before
    assert ttl_after <= 15
    assert await store_a.release(session_id, "conn-a") is True
    assert await client_a.get(key) is None

    # After release, Replica B acquires
    assert await store_b.acquire(session_id, "conn-b") is True
    assert await client_a.get(key) == b"conn-b"

    # Late release from dying Replica A does NOT delete Replica B's lease
    assert await store_a.release(session_id, "conn-a") is False
    assert await store_a.renew(session_id, "conn-a") is False
    assert await client_a.get(key) == b"conn-b"


async def test_redis_lease_expiry_prevents_old_socket_delete() -> None:
    server = fakeredis.FakeServer()
    client = fakeredis.FakeAsyncRedis(server=server)
    store = RedisConnectionLeaseStore(client=client, ttl_seconds=1)
    session_id = str(uuid.uuid4())

    assert await store.acquire(session_id, "conn-old") is True
    await asyncio.sleep(1.1)

    assert await store.renew(session_id, "conn-old") is False
    assert await store.acquire(session_id, "conn-new") is True
    assert await store.release(session_id, "conn-old") is False
    assert await client.get(f"{DEFAULT_LEASE_KEY_PREFIX}:{session_id}") == b"conn-new"


# ---------------------------------------------------------------------------
# WebSocket route integration tests
# ---------------------------------------------------------------------------


def _build_ws_test_client(
    *,
    heartbeat_interval: float = 300.0,
    heartbeat_timeout: float = 300.0,
    lease_store=None,
):
    settings = _make_settings()
    engine, factory = _make_db()
    deps = _WsRouterDeps(
        settings=settings,
        get_db=lambda: factory(),
        event_buffer=TelemetryEventBuffer(maxlen=128),
        heartbeat_interval_seconds=heartbeat_interval,
        heartbeat_timeout_seconds=heartbeat_timeout,
        lease_store=lease_store,
    )
    app = FastAPI()
    app.include_router(build_ws_router(deps))
    return TestClient(app), settings, factory, engine


def test_duplicate_websocket_rejected_with_4010_and_first_stays_alive() -> None:
    client, settings, factory, _ = _build_ws_test_client()
    participant_id, session_id = _seed_session(factory)
    token = issue_session_token(
        participant_id, session_id, AppRole.LEARNER, settings=settings, now=NOW
    )

    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws1:
        ready = ws1.receive_json()
        assert ready["type"] == "session_ready"

        # Second simultaneous connection for the same session must be rejected 4010
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws2:
                ws2.receive_text()
        assert exc_info.value.code == WS_CLOSE_SESSION_ALREADY_CONNECTED
        assert (
            exc_info.value.reason
            == "Session already has an active WebSocket connection."
        )

        # First socket must remain fully functional
        ws1.send_json(
            _envelope(
                "browser_event",
                {"event_type": "focus"},
                session_id=str(session_id),
            )
        )
        ack = ws1.receive_json()
        assert ack["type"] == "ack"

    # Once first socket closes cleanly, lease is released and reconnect succeeds
    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws3:
        ready3 = ws3.receive_json()
        assert ready3["type"] == "session_ready"


def test_heartbeat_closes_silent_client_with_4007_and_releases_lease() -> None:
    lease_store = InMemoryConnectionLeaseStore(ttl_seconds=15)
    client, settings, factory, _ = _build_ws_test_client(
        heartbeat_interval=0.05,
        heartbeat_timeout=0.15,
        lease_store=lease_store,
    )
    participant_id, session_id = _seed_session(factory)
    token = issue_session_token(
        participant_id, session_id, AppRole.LEARNER, settings=settings, now=NOW
    )

    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        # Receive pings without replying pong until server closes 4007
        saw_ping = False
        deadline = time.monotonic() + 2.0
        with pytest.raises(WebSocketDisconnect) as exc_info:
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "ping":
                    saw_ping = True
        assert saw_ping is True
        assert exc_info.value.code == WS_CLOSE_HEARTBEAT_TIMEOUT
        assert exc_info.value.reason == "Heartbeat timeout."

    # Lease must be released after timeout disconnect so reconnect succeeds
    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws2:
        ready2 = ws2.receive_json()
        assert ready2["type"] == "session_ready"


def test_heartbeat_pong_keeps_connection_alive_and_renews_lease() -> None:
    renew_calls: list[tuple[str, str]] = []

    class _TrackingLeaseStore(InMemoryConnectionLeaseStore):
        async def renew(self, session_id: str, conn_id: str) -> bool:
            renew_calls.append((session_id, conn_id))
            return await super().renew(session_id, conn_id)

    lease_store = _TrackingLeaseStore(ttl_seconds=15)
    client, settings, factory, _ = _build_ws_test_client(
        heartbeat_interval=0.05,
        heartbeat_timeout=0.18,
        lease_store=lease_store,
    )
    participant_id, session_id = _seed_session(factory)
    token = issue_session_token(
        participant_id, session_id, AppRole.LEARNER, settings=settings, now=NOW
    )

    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        end_at = time.monotonic() + 0.35
        pongs_sent = 0
        while time.monotonic() < end_at:
            msg = ws.receive_json()
            if msg.get("type") == "ping":
                ws.send_json({"type": "pong"})
                pongs_sent += 1

        assert pongs_sent >= 3
        # Confirm socket is still alive past heartbeat_timeout
        ws.send_json(
            _envelope(
                "browser_event",
                {"event_type": "focus"},
                session_id=str(session_id),
            )
        )
        reply = ws.receive_json()
        while reply.get("type") == "ping":
            ws.send_json({"type": "pong"})
            reply = ws.receive_json()
        assert reply["type"] == "ack"

    assert len(renew_calls) >= 3
    assert all(sid == str(session_id) for sid, _ in renew_calls)


def test_pong_after_lease_lost_closes_socket_with_4007_and_preserves_new_owner() -> None:
    clock_now = [100.0]
    lease_store = InMemoryConnectionLeaseStore(
        ttl_seconds=15, clock=lambda: clock_now[0]
    )
    client, settings, factory, _ = _build_ws_test_client(
        heartbeat_interval=300.0,
        heartbeat_timeout=300.0,
        lease_store=lease_store,
    )
    participant_id, session_id = _seed_session(factory)
    token = issue_session_token(
        participant_id, session_id, AppRole.LEARNER, settings=settings, now=NOW
    )

    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        # Advance injected monotonic clock past TTL and let a newer socket acquire
        clock_now[0] = 120.0
        assert asyncio.run(lease_store.acquire(str(session_id), "new-owner-conn")) is True

        # Old socket sends pong; renewal fails and server closes 4007
        ws.send_json({"type": "pong"})
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
        assert exc_info.value.code == WS_CLOSE_HEARTBEAT_TIMEOUT
        assert exc_info.value.reason == "Connection lease expired."

    # New owner's lease must still be intact after old socket's finally release
    assert asyncio.run(lease_store.acquire(str(session_id), "intruder")) is False
    assert asyncio.run(lease_store.release(str(session_id), "new-owner-conn")) is True


def test_two_pending_sessions_cannot_both_activate() -> None:
    """Regression test for the two-PENDING-sessions bypass across Layer 1 & 2."""
    lease_store = InMemoryConnectionLeaseStore(ttl_seconds=25)
    client, settings, factory, _ = _build_ws_test_client(lease_store=lease_store)

    with factory() as db:
        participant = Participant(
            lti_issuer="https://lms.example.edu",
            lms_user_reference=f"student-{uuid.uuid4()}",
        )
        policy = PolicyConfig(name=f"pol-{uuid.uuid4()}", is_active=True)
        db.add_all([participant, policy])
        db.flush()
        s1 = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="course-1",
            exam_reference="exam-1",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.PENDING,
            consent_recorded_at=NOW,
            started_at=NOW,
        )
        s2 = ExamSession(
            participant_id=participant.id,
            policy_config_id=policy.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="course-1",
            exam_reference="exam-2",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.PENDING,
            consent_recorded_at=NOW,
            started_at=NOW,
        )
        db.add_all([s1, s2])
        db.commit()
        pid, s1_id, s2_id = participant.id, s1.id, s2.id

    tok1 = issue_session_token(pid, s1_id, AppRole.LEARNER, settings=settings, now=NOW)
    tok2 = issue_session_token(pid, s2_id, AppRole.LEARNER, settings=settings, now=NOW)

    with client.websocket_connect("/ws", subprotocols=_subprotocols_for(tok1)) as ws1:
        assert ws1.receive_json()["type"] == "session_ready"

        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws", subprotocols=_subprotocols_for(tok2)) as ws2:
                ws2.receive_text()
        assert exc_info.value.code == WS_CLOSE_SESSION_ALREADY_CONNECTED
        assert (
            exc_info.value.reason
            == "Participant already has another active exam session."
        )

    with factory() as db:
        assert db.get(ExamSession, s1_id).status == SessionStatus.ACTIVE
        assert db.get(ExamSession, s2_id).status == SessionStatus.PENDING

    # Lease for S2 must have been released after the 4010 rejection.
    assert asyncio.run(lease_store.acquire(str(s2_id), "probe")) is True
    assert asyncio.run(lease_store.release(str(s2_id), "probe")) is True


def test_case3_4008_early_exit_releases_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    """When identity backend is unavailable without override (4008), lease is freed."""
    from proctoring_engine.inference import identity_match

    def _boom():
        raise ImportError("mocked missing face_recognition")

    monkeypatch.setattr(identity_match, "FaceRecognitionBackend", _boom)

    lease_store = InMemoryConnectionLeaseStore(ttl_seconds=25)
    client, settings, factory, _ = _build_ws_test_client(lease_store=lease_store)
    participant_id, session_id = _seed_session(factory)
    token = issue_session_token(
        participant_id, session_id, AppRole.LEARNER, settings=settings, now=NOW
    )

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws:
            ws.receive_text()
    assert exc_info.value.code == 4008
    assert asyncio.run(lease_store.acquire(str(session_id), "probe")) is True
    assert asyncio.run(lease_store.release(str(session_id), "probe")) is True


def test_redis_lease_store_wired_end_to_end_in_ws_router() -> None:
    """Two separate FastAPI apps / routers sharing one FakeServer simulate two pods."""
    server = fakeredis.FakeServer()
    settings = _make_settings()
    _, factory = _make_db()
    participant_id, session_id = _seed_session(factory)
    token = issue_session_token(
        participant_id, session_id, AppRole.LEARNER, settings=settings, now=NOW
    )

    def _make_pod_client() -> TestClient:
        lease_store = RedisConnectionLeaseStore(
            client=fakeredis.FakeAsyncRedis(server=server), ttl_seconds=25
        )
        deps = _WsRouterDeps(
            settings=settings,
            get_db=lambda: factory(),
            event_buffer=TelemetryEventBuffer(maxlen=128),
            heartbeat_interval_seconds=300.0,
            heartbeat_timeout_seconds=300.0,
            lease_store=lease_store,
        )
        app = FastAPI()
        app.include_router(build_ws_router(deps))
        return TestClient(app)

    pod_a = _make_pod_client()
    pod_b = _make_pod_client()

    with pod_a.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws1:
        assert ws1.receive_json()["type"] == "session_ready"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with pod_b.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws2:
                ws2.receive_text()
        assert exc_info.value.code == WS_CLOSE_SESSION_ALREADY_CONNECTED

    # After pod_a disconnects, pod_b can acquire the lease and connect
    with pod_b.websocket_connect("/ws", subprotocols=_subprotocols_for(token)) as ws3:
        assert ws3.receive_json()["type"] == "session_ready"
