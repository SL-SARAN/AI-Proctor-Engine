"""Tests for standalone ``proctoring_engine.worker`` and ``RUN_EMBEDDED_WORKERS``."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from proctoring_engine.api import app as fastapi_app
from proctoring_engine.config import get_settings
from proctoring_engine.models import (
    Base,
    ExamSession,
    LmsDeliveryOutbox,
    LmsDeliveryStatus,
    Participant,
    PolicyConfig,
    SessionStatus,
)
from proctoring_engine.orchestration._lms_delivery import (
    LmsDeliveryResponse,
    process_due_lms_deliveries,
)
from proctoring_engine.worker import WorkerConfig, WorkerRunner, _run_from_env


async def _wait_for_port(runner: WorkerRunner, task: asyncio.Task[None]) -> int:
    deadline = time.monotonic() + 5.0
    while runner.bound_port is None:
        if task.done():
            task.result()
            raise AssertionError("Worker exited before binding health port")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for worker health server port")
        await asyncio.sleep(0.01)
    return runner.bound_port


async def _http_raw(
    port: int, path: str, *, method: str = "GET"
) -> tuple[int, bytes, dict]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(
            f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii")
        )
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=3.0)
    finally:
        writer.close()
        await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    status_code = int(status_line.split(" ")[1])
    parsed = json.loads(body.decode("utf-8")) if body else {}
    return status_code, body, parsed


async def _http_get(
    port: int, path: str, *, method: str = "GET"
) -> tuple[int, dict]:
    code, _raw, parsed = await _http_raw(port, path, method=method)
    return code, parsed


def _make_sqlite_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def test_config_parses_run_embedded_workers_and_validates_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUN_EMBEDDED_WORKERS", "false")
    monkeypatch.setenv("WORKER_HEALTH_HOST", "")
    monkeypatch.setenv("WORKER_HEALTH_PORT", "9099")
    monkeypatch.setenv("WORKER_DRAIN_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("WORKER_HEARTBEAT_STALE_SECONDS", "45")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    s = get_settings()
    assert s.run_embedded_workers is False
    assert s.worker_health_host == "0.0.0.0"
    assert s.worker_health_port == 9099
    assert s.worker_drain_timeout_seconds == 12.5
    assert s.worker_heartbeat_stale_seconds == 45.0
    assert s.redis_url == "redis://localhost:6379/0"

    monkeypatch.setenv("WORKER_HEALTH_PORT", "70000")
    with pytest.raises(ValueError, match="WORKER_HEALTH_PORT"):
        get_settings()

    monkeypatch.setenv("WORKER_HEALTH_PORT", "8081")
    monkeypatch.setenv("WORKER_DRAIN_TIMEOUT_SECONDS", "nan")
    with pytest.raises(ValueError, match="WORKER_DRAIN_TIMEOUT_SECONDS"):
        get_settings()


def test_api_lifespan_respects_run_embedded_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "true")
    monkeypatch.setenv("LTI_TOOL_CLIENT_ID", "cid")
    monkeypatch.setenv("LTI_LAUNCH_URL", "http://localhost:8000/lti/launch")
    monkeypatch.setenv("SESSION_TOKEN_SECRET", "s" * 40)
    monkeypatch.setenv("INTERNAL_TERMINATE_TOKEN", "t" * 40)
    monkeypatch.setenv("LMS_CALLBACK_URL", "https://lms.example.edu/hook")
    monkeypatch.setenv("RUN_EMBEDDED_WORKERS", "false")

    from proctoring_engine.lti import reset_lti_settings
    from proctoring_engine.orchestration import reset_orchestration_settings

    reset_lti_settings()
    reset_orchestration_settings()
    try:
        with patch(
            "proctoring_engine.orchestration._lms_delivery.LmsDeliveryWorker"
        ) as mock_worker_cls:
            with TestClient(fastapi_app) as client:
                assert client.get("/healthz").status_code == 200
            mock_worker_cls.assert_not_called()

        monkeypatch.setenv("RUN_EMBEDDED_WORKERS", "true")
        with patch(
            "proctoring_engine.orchestration._lms_delivery.LmsDeliveryWorker"
        ) as mock_worker_cls:
            with TestClient(fastapi_app) as client:
                assert client.get("/healthz").status_code == 200
            mock_worker_cls.assert_called_once()
            mock_worker_cls.return_value.start.assert_called_once()
            mock_worker_cls.return_value.stop.assert_called_once()
    finally:
        reset_lti_settings()
        reset_orchestration_settings()


def test_worker_probes_reflect_db_redis_heartbeat_head_and_errors() -> None:
    async def _run() -> None:
        engine, factory = _make_sqlite_engine()
        db_ok = [True]
        redis_ok = [True]
        fake_redis = MagicMock()
        fake_redis.ping.side_effect = lambda: redis_ok[0]

        runner = WorkerRunner(
            config=WorkerConfig(
                health_host="127.0.0.1",
                health_port=0,
                poll_interval_seconds=60.0,  # avoid racing stale-heartbeat check
                heartbeat_stale_seconds=0.5,
            ),
            engine=engine,
            get_db=factory,
            redis_client=fake_redis,
            db_check=lambda: db_ok[0],
        )
        task = asyncio.create_task(runner.run())
        port = await _wait_for_port(runner, task)

        # Healthy state
        code, body = await _http_get(port, "/healthz")
        assert code == 200 and body["status"] == "ok"
        code, body = await _http_get(port, "/readyz")
        assert code == 200 and body["status"] == "ready"
        assert body["checks"] == {"db": True, "redis": True, "heartbeat": True}

        # HEAD returns headers only (empty body per RFC 9110)
        code, raw_body, _ = await _http_raw(port, "/healthz", method="HEAD")
        assert code == 200 and raw_body == b""
        code, raw_body, _ = await _http_raw(port, "/readyz", method="HEAD")
        assert code == 200 and raw_body == b""

        # Unknown path / wrong method
        code, _ = await _http_get(port, "/nope")
        assert code == 404
        code, _ = await _http_get(port, "/healthz", method="POST")
        assert code == 405

        # Redis failure -> 503 on /readyz, 200 on /healthz
        redis_ok[0] = False
        code, body = await _http_get(port, "/readyz")
        assert code == 503 and body["checks"]["redis"] is False
        code, _ = await _http_get(port, "/healthz")
        assert code == 200
        redis_ok[0] = True

        # DB failure -> 503
        db_ok[0] = False
        code, body = await _http_get(port, "/readyz")
        assert code == 503 and body["checks"]["db"] is False
        db_ok[0] = True

        # Stale heartbeat -> 503
        runner.state.last_heartbeat_at = time.monotonic() - 10.0
        code, body = await _http_get(port, "/readyz")
        assert code == 503 and body["checks"]["heartbeat"] is False

        runner.request_shutdown()
        await asyncio.wait_for(task, timeout=5.0)
        fake_redis.close.assert_called_once()

        # Also verify redis_client=None reports "not_configured"
        engine2, factory2 = _make_sqlite_engine()
        runner2 = WorkerRunner(
            config=WorkerConfig(health_host="127.0.0.1", health_port=0),
            engine=engine2,
            get_db=factory2,
            redis_client=None,
        )
        task2 = asyncio.create_task(runner2.run())
        port2 = await _wait_for_port(runner2, task2)
        code, body = await _http_get(port2, "/readyz")
        assert code == 200 and body["checks"]["redis"] == "not_configured"
        runner2.request_shutdown()
        await asyncio.wait_for(task2, timeout=5.0)

    asyncio.run(_run())


def test_worker_gracefully_drains_and_releases_unstarted_claims(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_file = tmp_path / "worker.db"
        engine = create_engine(
            f"sqlite:///{db_file}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
        now = datetime.now(timezone.utc)
        with factory() as db:
            p = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="u-w")
            pol = PolicyConfig(name="w-pol", is_active=True)
            db.add_all([p, pol])
            db.flush()
            sess = ExamSession(
                participant_id=p.id,
                policy_config_id=pol.id,
                lti_issuer="https://lms.example.edu",
                lti_context_id="ctx-w",
                exam_reference="exam-w",
                attempt_reference=str(uuid.uuid4()),
                status=SessionStatus.TERMINATED,
                consent_recorded_at=now,
                started_at=now,
            )
            db.add(sess)
            db.flush()
            outbox1 = LmsDeliveryOutbox(
                exam_session_id=sess.id,
                target_status="terminated",
                idempotency_key=f"{sess.id}:tx-1",
                status=LmsDeliveryStatus.PENDING,
                next_attempt_at=now,
                payload={"session_id": str(sess.id), "status": "terminated"},
            )
            outbox2 = LmsDeliveryOutbox(
                exam_session_id=sess.id,
                target_status="terminated",
                idempotency_key=f"{sess.id}:tx-2",
                status=LmsDeliveryStatus.PENDING,
                next_attempt_at=now,
                payload={"session_id": str(sess.id), "status": "terminated"},
            )
            db.add_all([outbox1, outbox2])
            db.commit()
            outbox1_id = outbox1.id
            outbox2_id = outbox2.id

        entered = threading.Event()
        release = threading.Event()
        fake_redis = MagicMock()
        fake_redis.ping.return_value = True

        class _BlockingTransport:
            def __init__(self) -> None:
                self.calls = 0

            def send(self, url: str, *, payload: dict, idempotency_key: str):
                self.calls += 1
                entered.set()
                release.wait(timeout=5.0)
                return LmsDeliveryResponse(status_code=200)

        transport = _BlockingTransport()
        dispose_spy = MagicMock(wraps=engine.dispose)
        engine.dispose = dispose_spy  # type: ignore[method-assign]

        runner = WorkerRunner(
            config=WorkerConfig(
                health_host="127.0.0.1",
                health_port=0,
                poll_interval_seconds=0.05,
                drain_timeout_seconds=5.0,
                lms_callback_url="https://lms.example.edu/hook",
            ),
            engine=engine,
            get_db=factory,
            redis_client=fake_redis,
            transport=transport,
        )
        task = asyncio.create_task(runner.run())
        port = await _wait_for_port(runner, task)

        # Wait until the worker is mid-flight inside the first item
        assert await asyncio.to_thread(entered.wait, 3.0)

        # Signal shutdown while item 1 is in flight -> /readyz flips 503 immediately
        # without waiting on DB/Redis checks
        runner.request_shutdown()
        code, body = await _http_get(port, "/readyz")
        assert code == 503 and body["stopping"] is True
        assert body["checks"]["db"] == "skipped_stopping"
        code, _ = await _http_get(port, "/healthz")
        assert code == 200
        assert not task.done()

        # Release item 1 -> commits DELIVERED, stops before item 2 and releases item 2's claim
        release.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert transport.calls == 1

        fake_redis.close.assert_called_once()
        dispose_spy.assert_called_once()

        verify_engine = create_engine(f"sqlite:///{db_file}")
        verify_factory = sessionmaker(bind=verify_engine)
        try:
            with verify_factory() as db:
                r1 = db.query(LmsDeliveryOutbox).filter_by(id=outbox1_id).one()
                r2 = db.query(LmsDeliveryOutbox).filter_by(id=outbox2_id).one()
                assert r1.status == LmsDeliveryStatus.DELIVERED
                assert r1.last_http_status == 200
                # Unstarted item 2 was released back to attempt_count == 0
                assert r2.status == LmsDeliveryStatus.PENDING
                assert r2.attempt_count == 0
        finally:
            verify_engine.dispose()

    asyncio.run(_run())


def test_worker_external_cancel_still_drains_inflight_batch() -> None:
    async def _run() -> None:
        engine, factory = _make_sqlite_engine()
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def _batch() -> int:
            entered.set()
            release.wait(timeout=5.0)
            finished.set()
            return 1

        runner = WorkerRunner(
            config=WorkerConfig(
                health_host="127.0.0.1",
                health_port=0,
                drain_timeout_seconds=5.0,
            ),
            engine=engine,
            get_db=factory,
            process_batch=_batch,
        )
        task = asyncio.create_task(runner.run())
        await _wait_for_port(runner, task)
        assert await asyncio.to_thread(entered.wait, 3.0)

        # External task cancellation must still drain the in-flight batch
        task.cancel()
        await asyncio.sleep(0.05)
        assert not finished.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

    asyncio.run(_run())


def test_worker_boot_guard_blocks_hardcoded_policy_in_prod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("USE_HARDCODED_POLICY", "true")
    with patch("proctoring_engine.worker.build_engine") as mock_engine:
        with pytest.raises(RuntimeError, match="USE_HARDCODED_POLICY=true is forbidden"):
            asyncio.run(_run_from_env())
        mock_engine.assert_not_called()


def test_process_due_lms_deliveries_honors_heartbeat_callback() -> None:
    engine, factory = _make_sqlite_engine()
    now = datetime.now(timezone.utc)
    with factory() as db:
        p = Participant(lti_issuer="https://lms.example.edu", lms_user_reference="u-hb")
        pol = PolicyConfig(name="hb-pol", is_active=True)
        db.add_all([p, pol])
        db.flush()
        sess = ExamSession(
            participant_id=p.id,
            policy_config_id=pol.id,
            lti_issuer="https://lms.example.edu",
            lti_context_id="ctx-hb",
            exam_reference="exam-hb",
            attempt_reference=str(uuid.uuid4()),
            status=SessionStatus.TERMINATED,
            consent_recorded_at=now,
            started_at=now,
        )
        db.add(sess)
        db.flush()
        db.add(
            LmsDeliveryOutbox(
                exam_session_id=sess.id,
                target_status="terminated",
                idempotency_key=f"{sess.id}:hb-1",
                status=LmsDeliveryStatus.PENDING,
                next_attempt_at=now,
                payload={"session_id": str(sess.id), "status": "terminated"},
            )
        )
        db.commit()

    beats = [0]

    class _Ok:
        def send(self, url, *, payload, idempotency_key):
            return LmsDeliveryResponse(status_code=200)

    count = process_due_lms_deliveries(
        factory,
        transport=_Ok(),
        callback_url="https://lms.example.edu/hook",
        on_heartbeat=lambda: beats.__setitem__(0, beats[0] + 1),
    )
    assert count == 1
    assert beats[0] == 1


def test_k8s_manifests_configure_standalone_worker_probes_and_network() -> None:
    root = Path(__file__).resolve().parent.parent
    api_doc = yaml.safe_load((root / "k8s" / "03-deployment-api.yaml").read_text(encoding="utf-8"))
    api_env = {e["name"]: e["value"] for e in api_doc["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert api_env["RUN_EMBEDDED_WORKERS"] == "false"

    worker_doc = yaml.safe_load((root / "k8s" / "04-deployment-worker.yaml").read_text(encoding="utf-8"))
    wspec = worker_doc["spec"]["template"]["spec"]
    wcontainer = wspec["containers"][0]
    assert wspec["terminationGracePeriodSeconds"] == 30
    assert wcontainer["command"] == ["python", "-m", "proctoring_engine.worker"]
    assert wcontainer["ports"][0]["containerPort"] == 8081
    assert wcontainer["livenessProbe"]["httpGet"] == {"path": "/healthz", "port": "health"}
    assert wcontainer["readinessProbe"]["httpGet"] == {"path": "/readyz", "port": "health"}

    svc_doc = yaml.safe_load((root / "k8s" / "06-service-worker.yaml").read_text(encoding="utf-8"))
    assert 8081 in {p["port"] for p in svc_doc["spec"]["ports"]}

    np_docs = list(yaml.safe_load_all((root / "k8s" / "10-network-policies.yaml").read_text(encoding="utf-8")))
    worker_np = next(d for d in np_docs if d["metadata"]["name"] == "proctoring-engine-worker")
    egress_ports = {
        p["port"]
        for rule in worker_np["spec"]["egress"]
        for p in rule.get("ports", [])
    }
    assert 6379 in egress_ports
