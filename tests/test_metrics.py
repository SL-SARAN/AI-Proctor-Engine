"""Tests for Prometheus /metrics on API and standalone worker + bounded cardinality."""

from __future__ import annotations

import asyncio
import queue
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from proctoring_engine.api import app as fastapi_app
from proctoring_engine.metrics import (
    FLAGS_EMITTED_TOTAL,
    FRAMES_PROCESSED_TOTAL,
    LMS_DELIVERIES_TOTAL,
    SESSION_TRANSITIONS_TOTAL,
    WS_CLOSES_TOTAL,
    is_metrics_authorized,
    record_flag_emitted,
    record_frame_processed,
    record_inference_duration,
    record_lms_delivery,
    record_session_transition,
    record_ws_close,
    refresh_dynamic_gauges,
    register_flag_queue,
    render_metrics,
    unregister_flag_queue,
)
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
from proctoring_engine.orchestration._state_machine import (
    InvalidSessionTransition,
    apply_transition,
)
from proctoring_engine.worker import WorkerConfig, WorkerRunner


def _make_sqlite_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


async def _wait_for_port(runner: WorkerRunner, task: asyncio.Task[None]) -> int:
    deadline = time.monotonic() + 5.0
    while runner.bound_port is None:
        if task.done():
            task.result()
            raise AssertionError("Worker exited before binding port")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for worker port")
        await asyncio.sleep(0.01)
    return runner.bound_port


async def _raw_http(
    port: int,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        req_headers = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
        raw_req = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{req_headers}\r\n"
        writer.write(raw_req.encode("latin-1"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=3.0)
    finally:
        writer.close()
        await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status_code = int(lines[0].split(" ")[1])
    resp_headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, body


def test_metrics_labels_are_strictly_bounded() -> None:
    record_ws_close(4009)
    record_ws_close(9999)  # unbounded/unknown -> "other"
    record_frame_processed("face_presence")
    record_frame_processed(str(uuid.uuid4()))  # -> "other"
    record_inference_duration("head_pose_gaze", 0.042)
    record_flag_emitted("second_person")
    record_flag_emitted("book_detected")
    record_flag_emitted("session-secret-xyz")  # -> "other"
    record_lms_delivery("delivered")
    record_lms_delivery("custom-outcome")  # -> "other"
    record_session_transition("terminated", 0.015, succeeded=True)
    record_session_transition("bogus-status", 0.002, succeeded=True)

    payload, content_type = render_metrics()
    text = payload.decode("utf-8")
    assert content_type == CONTENT_TYPE_LATEST
    assert content_type.startswith("text/plain;") and "charset=utf-8" in content_type
    assert "session-secret-xyz" not in text
    assert "custom-outcome" not in text
    assert "bogus-status" not in text
    assert "proctoring_ws_closes_total{code=\"4009\"}" in text
    assert "proctoring_ws_closes_total{code=\"other\"}" in text
    assert "proctoring_flags_emitted_total{rule_code=\"second_person\"}" in text
    assert "proctoring_flags_emitted_total{rule_code=\"book_detected\"}" in text
    assert "proctoring_flags_emitted_total{rule_code=\"other\"}" in text
    assert "proctoring_lms_deliveries_total{outcome=\"delivered\"}" in text
    assert "proctoring_inference_duration_seconds_bucket{le=" in text
    assert "proctoring_apply_transition_duration_seconds_count" in text

    # Also ensure known objects are directly incremented cleanly.
    assert WS_CLOSES_TOTAL.labels(code="4009")._value.get() >= 1.0
    assert FRAMES_PROCESSED_TOTAL.labels(modality="head_pose_gaze")._value.get() >= 1.0
    assert FLAGS_EMITTED_TOTAL.labels(rule_code="second_person")._value.get() >= 1.0
    assert FLAGS_EMITTED_TOTAL.labels(rule_code="book_detected")._value.get() >= 1.0
    assert LMS_DELIVERIES_TOTAL.labels(outcome="delivered")._value.get() >= 1.0
    assert SESSION_TRANSITIONS_TOTAL.labels(target_status="terminated")._value.get() >= 1.0


def test_metrics_queue_depth_gauge_reflects_live_queues_without_drift() -> None:
    def _current_depth() -> float:
        body = render_metrics()[0].decode("utf-8")
        line = next(
            ln for ln in body.splitlines()
            if ln.startswith("proctoring_flag_persistence_queue_depth ")
        )
        return float(line.split()[1])

    baseline = _current_depth()
    q: queue.Queue[object] = queue.Queue()
    register_flag_queue(q)
    try:
        q.put("f1")
        q.put("f2")
        assert _current_depth() == baseline + 2.0
    finally:
        unregister_flag_queue(q)
    assert _current_depth() == baseline


def test_is_metrics_authorized_optional_bearer_token() -> None:
    assert is_metrics_authorized(None, None) is True
    assert is_metrics_authorized(None, "") is True
    assert is_metrics_authorized(None, "tok") is False
    assert is_metrics_authorized("Basic dG9r", "tok") is False
    assert is_metrics_authorized("Bearer wrong", "tok") is False
    assert is_metrics_authorized("Bearer tok", "tok") is True
    assert is_metrics_authorized("bearer tok", "tok") is True


def test_api_metrics_endpoint_open_and_protected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("METRICS_AUTH_TOKEN", raising=False)
    client = TestClient(fastapi_app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == CONTENT_TYPE_LATEST
    assert "proctoring_ws_active_connections" in resp.text

    monkeypatch.setenv("METRICS_AUTH_TOKEN", "s3cr3t-metrics-token")
    unauth = client.get("/metrics")
    assert unauth.status_code == 401
    assert unauth.headers["www-authenticate"] == "Bearer"
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.get("/metrics", headers={"Authorization": "Bearer s3cr3t-metrics-token"})
    assert ok.status_code == 200
    assert "proctoring_apply_transition_duration_seconds" in ok.text


def test_worker_metrics_endpoint_supports_get_head_and_bearer_auth() -> None:
    async def _run() -> None:
        engine, factory = _make_sqlite_engine()
        runner = WorkerRunner(
            config=WorkerConfig(
                health_host="127.0.0.1",
                health_port=0,
                poll_interval_seconds=60.0,
                metrics_auth_token="worker-secret",
            ),
            engine=engine,
            get_db=factory,
        )
        task = asyncio.create_task(runner.run())
        port = await _wait_for_port(runner, task)
        try:
            code, rheaders, _ = await _raw_http(port, "/metrics")
            assert code == 401
            assert rheaders["www-authenticate"] == "Bearer"
            code, _, _ = await _raw_http(
                port, "/metrics", headers={"Authorization": "Bearer bad"}
            )
            assert code == 401
            code, rheaders, body = await _raw_http(
                port, "/metrics", headers={"Authorization": "Bearer worker-secret"}
            )
            assert code == 200
            assert rheaders["content-type"] == CONTENT_TYPE_LATEST
            assert b"proctoring_lms_deliveries_total" in body

            code, rheaders, head_body = await _raw_http(
                port,
                "/metrics",
                method="HEAD",
                headers={"Authorization": "Bearer worker-secret"},
            )
            assert code == 200
            assert rheaders["content-type"] == CONTENT_TYPE_LATEST
            assert head_body == b""

            # Excessive headers (>64) return 431 cleanly.
            many_headers = {f"X-Pad-{i}": "v" for i in range(65)}
            code, _, _ = await _raw_http(port, "/metrics", headers=many_headers)
            assert code == 431
        finally:
            runner.request_shutdown()
            await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(_run())


def test_apply_transition_and_lms_delivery_update_prometheus_counters() -> None:
    engine, factory = _make_sqlite_engine()
    now = datetime.now(timezone.utc)
    try:
        before_term = SESSION_TRANSITIONS_TOTAL.labels(target_status="terminated")._value.get()
        before_active = SESSION_TRANSITIONS_TOTAL.labels(target_status="active")._value.get()
        before_deliv = LMS_DELIVERIES_TOTAL.labels(outcome="delivered")._value.get()
        before_retry = LMS_DELIVERIES_TOTAL.labels(outcome="failed_retrying")._value.get()
        before_dl = LMS_DELIVERIES_TOTAL.labels(outcome="dead_letter")._value.get()

        with factory() as db:
            p = Participant(
                lti_issuer="https://lms.example.edu",
                lms_user_reference=f"m-{uuid.uuid4()}",
            )
            pol = PolicyConfig(name=f"m-pol-{uuid.uuid4()}", is_active=True)
            db.add_all([p, pol])
            db.flush()
            sess = ExamSession(
                participant_id=p.id,
                policy_config_id=pol.id,
                lti_issuer="https://lms.example.edu",
                lti_context_id="ctx-m",
                exam_reference="exam-m",
                attempt_reference=str(uuid.uuid4()),
                status=SessionStatus.ACTIVE,
                consent_recorded_at=now,
                started_at=now,
            )
            db.add(sess)
            db.flush()
            apply_transition(
                sess,
                SessionStatus.TERMINATED,
                db=db,
                commit=True,
                lms_max_attempts=2,
            )
            # Invalid transition must NOT increment SESSION_TRANSITIONS_TOTAL.
            with pytest.raises(InvalidSessionTransition):
                apply_transition(sess, SessionStatus.ACTIVE, db=db, commit=True)

        assert (
            SESSION_TRANSITIONS_TOTAL.labels(target_status="terminated")._value.get()
            == before_term + 1.0
        )
        assert (
            SESSION_TRANSITIONS_TOTAL.labels(target_status="active")._value.get()
            == before_active
        )

        class _FailTransport:
            def send(self, url, *, payload, idempotency_key):
                return LmsDeliveryResponse(status_code=503, error="upstream down")

        # Attempt 1 -> failed_retrying, attempt 2 -> dead_letter.
        t1 = now + timedelta(seconds=1)
        assert process_due_lms_deliveries(
            factory,
            transport=_FailTransport(),
            callback_url="https://lms.example.edu/hook",
            now=t1,
            base_backoff_seconds=1.0,
        ) == 1
        assert (
            LMS_DELIVERIES_TOTAL.labels(outcome="failed_retrying")._value.get()
            == before_retry + 1.0
        )
        assert process_due_lms_deliveries(
            factory,
            transport=_FailTransport(),
            callback_url="https://lms.example.edu/hook",
            now=t1 + timedelta(seconds=5),
        ) == 1
        assert (
            LMS_DELIVERIES_TOTAL.labels(outcome="dead_letter")._value.get()
            == before_dl + 1.0
        )

        # Fresh row succeeds -> delivered.
        with factory() as db:
            sess2 = db.query(ExamSession).first()
            db.add(
                LmsDeliveryOutbox(
                    exam_session_id=sess2.id,
                    target_status="terminated",
                    idempotency_key=f"{sess2.id}:ok-1",
                    status=LmsDeliveryStatus.PENDING,
                    next_attempt_at=now,
                    payload={"session_id": str(sess2.id), "status": "terminated"},
                )
            )
            db.commit()

        class _OkTransport:
            def send(self, url, *, payload, idempotency_key):
                return LmsDeliveryResponse(status_code=200)

        processed = process_due_lms_deliveries(
            factory,
            transport=_OkTransport(),
            callback_url="https://lms.example.edu/hook",
            now=t1 + timedelta(seconds=10),
        )
        assert processed == 1
        assert (
            LMS_DELIVERIES_TOTAL.labels(outcome="delivered")._value.get()
            == before_deliv + 1.0
        )
    finally:
        engine.dispose()
