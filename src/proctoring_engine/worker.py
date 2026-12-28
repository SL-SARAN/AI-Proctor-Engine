"""Standalone background worker entrypoint (`python -m proctoring_engine.worker`).

Runs background maintenance/delivery loops (currently the transactional
``lms_delivery_outbox`` worker) outside the public API/WebSocket pods,
with:

* Graceful ``SIGINT`` / ``SIGTERM`` handling: stops accepting new poll
  cycles, flips ``/readyz`` to ``503`` immediately, signals cooperative
  stop to any multi-item batch (releasing unstarted claims), waits for
  the in-flight delivery pass to complete (bounded by
  ``WORKER_DRAIN_TIMEOUT_SECONDS``), then closes the health server,
  disposes the SQLAlchemy engine pool, and closes the Redis client.
* Lightweight stdlib ``asyncio.start_server`` HTTP probe server on
  ``WORKER_HEALTH_HOST:WORKER_HEALTH_PORT`` (default ``0.0.0.0:8081``)
  exposing ``GET``/``HEAD`` ``/healthz`` (liveness) and ``/readyz``
  (readiness: checks drain state, DB ``SELECT 1``, optional Redis
  ``PING``, and worker-loop heartbeat freshness).
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from os import getenv
from typing import Any, Callable

from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from proctoring_engine.config import Settings, assert_policy_config_safe, get_settings
from proctoring_engine.database import build_engine
from proctoring_engine.metrics import is_metrics_authorized, render_metrics
from proctoring_engine.orchestration._lms_delivery import (
    HttpLmsDeliveryTransport,
    LmsDeliveryTransport,
    process_due_lms_deliveries,
)


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WorkerState:
    """Mutable liveness/readiness state shared by worker loop and probe server."""

    started: bool = False
    stopping: bool = False
    last_heartbeat_at: float = field(default_factory=time.monotonic)
    poll_count: int = 0
    last_processed_count: int = 0
    last_error: str | None = None
    lms_delivery_enabled: bool = False

    def heartbeat(self) -> None:
        self.last_heartbeat_at = time.monotonic()

    def heartbeat_age_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.last_heartbeat_at)


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Runtime configuration for :class:`WorkerRunner`."""

    health_host: str = "0.0.0.0"
    health_port: int = 8081
    poll_interval_seconds: float = 2.0
    batch_size: int = 25
    base_backoff_seconds: float = 5.0
    max_backoff_seconds: float = 300.0
    drain_timeout_seconds: float = 25.0
    heartbeat_stale_seconds: float = 30.0
    probe_timeout_seconds: float = 2.0
    lms_callback_url: str | None = None
    lms_callback_bearer_token: str | None = None
    metrics_auth_token: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "WorkerConfig":
        raw_url = (getenv("LMS_CALLBACK_URL") or "").strip() or None
        raw_tok = (getenv("LMS_CALLBACK_BEARER_TOKEN") or "").strip() or None
        return cls(
            health_host=settings.worker_health_host,
            health_port=settings.worker_health_port,
            drain_timeout_seconds=settings.worker_drain_timeout_seconds,
            heartbeat_stale_seconds=settings.worker_heartbeat_stale_seconds,
            lms_callback_url=raw_url,
            lms_callback_bearer_token=raw_tok,
            metrics_auth_token=settings.metrics_auth_token,
        )


def _format_raw_http_response(
    status_code: int,
    reason: str,
    payload: bytes,
    *,
    content_type: str,
    include_body: bool = True,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> bytes:
    header_lines = [
        f"HTTP/1.1 {status_code} {reason}",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(payload)}",
        "Connection: close",
    ]
    for name, value in extra_headers:
        header_lines.append(f"{name}: {value}")
    header = ("\r\n".join(header_lines) + "\r\n\r\n").encode("ascii")
    return header + payload if include_body else header


def _format_http_response(
    status_code: int,
    reason: str,
    body: dict[str, Any],
    *,
    include_body: bool = True,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> bytes:
    payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
    return _format_raw_http_response(
        status_code,
        reason,
        payload,
        content_type="application/json",
        include_body=include_body,
        extra_headers=extra_headers,
    )


def _default_db_check(engine: Engine) -> bool:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True


def _default_redis_check(redis_client: object) -> bool:
    return bool(redis_client.ping())  # type: ignore[attr-defined]


class WorkerRunner:
    """Asyncio-managed standalone worker with HTTP health probes and graceful drain."""

    def __init__(
        self,
        *,
        config: WorkerConfig,
        engine: Engine,
        get_db: Callable[[], Session],
        redis_client: object | None = None,
        transport: LmsDeliveryTransport | None = None,
        db_check: Callable[[], bool] | None = None,
        redis_check: Callable[[], bool] | None = None,
        process_batch: Callable[[], int] | None = None,
    ) -> None:
        self._config = config
        self._engine = engine
        self._get_db = get_db
        self._redis_client = redis_client
        self._transport = transport or (
            HttpLmsDeliveryTransport(bearer_token=config.lms_callback_bearer_token)
            if config.lms_callback_url
            else None
        )
        self._db_check = db_check or (lambda: _default_db_check(self._engine))
        self._redis_check = redis_check or (
            (lambda: _default_redis_check(self._redis_client))
            if self._redis_client is not None
            else None
        )
        self._process_batch = process_batch
        self.state = WorkerState(
            lms_delivery_enabled=bool(
                self._process_batch is not None or self._config.lms_callback_url
            )
        )
        self.stop_event = asyncio.Event()
        self._thread_stop = threading.Event()
        self._server: asyncio.AbstractServer | None = None
        self.bound_port: int | None = None
        self._resources_closed = False

    def request_shutdown(self) -> None:
        """Signal the runner to drain in-flight work and exit cleanly."""
        self.state.stopping = True
        self._thread_stop.set()
        self.stop_event.set()

    async def start_health_server(self) -> None:
        """Bind and start the minimal HTTP probe server."""
        self._server = await asyncio.start_server(
            self._handle_http_client,
            host=self._config.health_host,
            port=self._config.health_port,
        )
        sockets = self._server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        logger.info(
            "Worker health server listening on %s:%s (/healthz, /readyz, /metrics).",
            self._config.health_host,
            self.bound_port if self.bound_port is not None else self._config.health_port,
        )

    async def _check_dependency(self, fn: Callable[[], bool]) -> bool:
        try:
            return bool(
                await asyncio.wait_for(
                    asyncio.to_thread(fn),
                    timeout=self._config.probe_timeout_seconds,
                )
            )
        except Exception:
            logger.warning("Worker readiness dependency check failed.", exc_info=True)
            return False

    async def _build_readiness_payload(self) -> tuple[int, str, dict[str, Any]]:
        heartbeat_age = round(self.state.heartbeat_age_seconds(), 3)
        # Short-circuit while draining so /readyz flips to 503 immediately
        # even if DB or Redis is slow or unavailable during pod termination.
        if self.state.stopping:
            return (
                503,
                "Service Unavailable",
                {
                    "status": "not_ready",
                    "stopping": True,
                    "checks": {
                        "db": "skipped_stopping",
                        "redis": (
                            "skipped_stopping"
                            if self._redis_check is not None
                            else "not_configured"
                        ),
                        "heartbeat": heartbeat_age <= self._config.heartbeat_stale_seconds,
                    },
                    "heartbeat_age_seconds": heartbeat_age,
                    "lms_delivery_enabled": self.state.lms_delivery_enabled,
                    "poll_count": self.state.poll_count,
                },
            )

        heartbeat_ok = heartbeat_age <= self._config.heartbeat_stale_seconds
        db_ok = await self._check_dependency(self._db_check)
        redis_ok = (
            await self._check_dependency(self._redis_check)
            if self._redis_check is not None
            else True
        )
        ready = self.state.started and db_ok and redis_ok and heartbeat_ok
        body: dict[str, Any] = {
            "status": "ready" if ready else "not_ready",
            "stopping": False,
            "checks": {
                "db": db_ok,
                "redis": redis_ok if self._redis_check is not None else "not_configured",
                "heartbeat": heartbeat_ok,
            },
            "heartbeat_age_seconds": heartbeat_age,
            "lms_delivery_enabled": self.state.lms_delivery_enabled,
            "poll_count": self.state.poll_count,
        }
        return (200, "OK", body) if ready else (503, "Service Unavailable", body)

    async def _handle_http_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            try:
                raw_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            except ValueError:
                resp = _format_http_response(
                    400, "Bad Request", {"status": "bad_request"}
                )
                writer.write(resp)
                await asyncio.wait_for(writer.drain(), timeout=1.0)
                return

            if not raw_line:
                return
            parts = raw_line.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                resp = _format_http_response(
                    400, "Bad Request", {"status": "bad_request"}
                )
                writer.write(resp)
                await asyncio.wait_for(writer.drain(), timeout=1.0)
                return

            method, raw_path = parts[0], parts[1]
            path = raw_path.split("?", 1)[0]
            include_body = method != "HEAD"

            # Read bounded request headers so /metrics can enforce optional Bearer auth.
            authorization: str | None = None
            headers_complete = False
            for _ in range(64):
                try:
                    hline = await asyncio.wait_for(reader.readline(), timeout=2.0)
                except ValueError:
                    resp = _format_http_response(
                        400, "Bad Request", {"status": "bad_request"}
                    )
                    writer.write(resp)
                    await asyncio.wait_for(writer.drain(), timeout=1.0)
                    return
                if not hline or hline in (b"\r\n", b"\n"):
                    headers_complete = True
                    break
                decoded = hline.decode("latin-1").strip()
                name, sep, value = decoded.partition(":")
                if sep and name.strip().lower() == "authorization":
                    authorization = value.strip()

            if not headers_complete:
                resp = _format_http_response(
                    431,
                    "Request Header Fields Too Large",
                    {"status": "request_header_fields_too_large"},
                    include_body=include_body,
                )
                writer.write(resp)
                await asyncio.wait_for(writer.drain(), timeout=1.0)
                return

            if method not in ("GET", "HEAD"):
                resp = _format_http_response(
                    405, "Method Not Allowed", {"status": "method_not_allowed"}
                )
            elif path == "/healthz":
                resp = _format_http_response(
                    200,
                    "OK",
                    {
                        "status": "ok",
                        "stopping": self.state.stopping,
                        "lms_delivery_enabled": self.state.lms_delivery_enabled,
                    },
                    include_body=include_body,
                )
            elif path == "/readyz":
                code, reason, body = await self._build_readiness_payload()
                resp = _format_http_response(
                    code, reason, body, include_body=include_body
                )
            elif path == "/metrics":
                if not is_metrics_authorized(
                    authorization, self._config.metrics_auth_token
                ):
                    resp = _format_http_response(
                        401,
                        "Unauthorized",
                        {"status": "unauthorized"},
                        include_body=include_body,
                        extra_headers=(("WWW-Authenticate", "Bearer"),),
                    )
                else:
                    payload, content_type = render_metrics()
                    resp = _format_raw_http_response(
                        200,
                        "OK",
                        payload,
                        content_type=content_type,
                        include_body=include_body,
                    )
            else:
                resp = _format_http_response(
                    404, "Not Found", {"status": "not_found"}, include_body=include_body
                )

            writer.write(resp)
            await asyncio.wait_for(writer.drain(), timeout=1.0)
        except (asyncio.TimeoutError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception:
            logger.exception("Error handling worker health probe request.")
        finally:
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except Exception:
                pass

    def _run_one_batch_sync(self) -> int:
        if self._process_batch is not None:
            return self._process_batch()
        if not self._config.lms_callback_url or self._transport is None:
            return 0
        return process_due_lms_deliveries(
            self._get_db,
            transport=self._transport,
            callback_url=self._config.lms_callback_url,
            batch_size=self._config.batch_size,
            base_backoff_seconds=self._config.base_backoff_seconds,
            max_backoff_seconds=self._config.max_backoff_seconds,
            stop_event=self._thread_stop,
            on_heartbeat=self.state.heartbeat,
        )

    async def close_resources(self) -> None:
        """Close probe server, dispose SQLAlchemy pool, and close Redis."""
        if self._resources_closed:
            return
        self._resources_closed = True

        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                logger.warning("Error closing worker health server.", exc_info=True)
            self._server = None

        if self._redis_client is not None:
            try:
                self._redis_client.close()  # type: ignore[attr-defined]
            except Exception:
                logger.warning("Error closing worker Redis client.", exc_info=True)

        try:
            self._engine.dispose()
        except Exception:
            logger.warning("Error disposing worker DB engine.", exc_info=True)

    async def _drain_inflight(self, inflight_task: asyncio.Task[int] | None) -> bool:
        """Wait up to ``drain_timeout_seconds`` for ``inflight_task``."""
        if inflight_task is None or inflight_task.done():
            return True
        logger.info(
            "Draining in-flight worker delivery pass (timeout=%.1fs).",
            self._config.drain_timeout_seconds,
        )
        try:
            await asyncio.wait_for(
                asyncio.shield(inflight_task),
                timeout=self._config.drain_timeout_seconds,
            )
            return True
        except asyncio.TimeoutError:
            logger.error(
                "Timed out waiting for in-flight worker pass after %.1fs.",
                self._config.drain_timeout_seconds,
            )
            return False
        except Exception:
            logger.exception("In-flight worker pass failed during drain.")
            return True

    async def run(self) -> None:
        """Start probes, run poll loop until shutdown, drain in-flight work."""
        self.state.started = True
        self.state.heartbeat()
        if not self.state.lms_delivery_enabled:
            logger.warning(
                "LMS_CALLBACK_URL is not set; worker running idle with health probes active."
            )

        await self.start_health_server()
        inflight_task: asyncio.Task[int] | None = None
        try:
            while not self.stop_event.is_set():
                self.state.heartbeat()
                if self.state.lms_delivery_enabled:
                    inflight_task = asyncio.create_task(
                        asyncio.to_thread(self._run_one_batch_sync)
                    )
                    stop_waiter = asyncio.create_task(self.stop_event.wait())
                    try:
                        done, _pending = await asyncio.wait(
                            {inflight_task, stop_waiter},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not stop_waiter.done():
                            stop_waiter.cancel()
                            try:
                                await stop_waiter
                            except asyncio.CancelledError:
                                pass

                    if inflight_task in done:
                        try:
                            processed = inflight_task.result()
                            self.state.last_processed_count = processed
                            self.state.last_error = None
                        except Exception as exc:
                            self.state.last_error = str(exc)[:512]
                            processed = 0
                            logger.exception("Worker LMS delivery pass failed.")
                        inflight_task = None
                        self.state.poll_count += 1
                        self.state.heartbeat()
                    else:
                        # Shutdown signaled while batch is still in flight;
                        # break immediately into finally -> _drain_inflight().
                        break
                else:
                    processed = 0

                if self.stop_event.is_set():
                    break

                if processed == 0:
                    try:
                        await asyncio.wait_for(
                            self.stop_event.wait(),
                            timeout=self._config.poll_interval_seconds,
                        )
                    except asyncio.TimeoutError:
                        pass
        finally:
            self.state.stopping = True
            self._thread_stop.set()
            await self._drain_inflight(inflight_task)
            await self.close_resources()
            logger.info("Worker shutdown complete.")


def _install_signal_handlers(runner: WorkerRunner) -> Callable[[], None]:
    loop = asyncio.get_running_loop()
    prev_win_handlers: dict[signal.Signals, Any] = {}
    added_loop_handlers: list[signal.Signals] = []

    def _handle_sig(sig_name: str) -> None:
        logger.info("Received %s; initiating graceful worker drain.", sig_name)
        runner.request_shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _handle_sig, sig.name)
            added_loop_handlers.append(sig)
        except NotImplementedError:
            prev_win_handlers[sig] = signal.getsignal(sig)

            def _win_handler(_signum: int, _frame: Any, _name: str = sig.name) -> None:
                try:
                    loop.call_soon_threadsafe(_handle_sig, _name)
                except RuntimeError:
                    pass

            signal.signal(sig, _win_handler)

    def _restore() -> None:
        for sig in added_loop_handlers:
            try:
                loop.remove_signal_handler(sig)
            except Exception:
                pass
        for sig, prev in prev_win_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass

    return _restore


async def _run_from_env() -> None:
    settings = get_settings()
    assert_policy_config_safe(settings)
    config = WorkerConfig.from_settings(settings)

    worker_engine = build_engine(settings.database_url)
    redis_client: object | None = None
    try:
        session_factory = sessionmaker(
            bind=worker_engine, autoflush=False, expire_on_commit=False
        )
        if settings.redis_url:
            try:
                import redis as redis_sync
            except ImportError as exc:  # pragma: no cover - defensive
                raise RuntimeError(
                    "redis package is required when REDIS_URL is set"
                ) from exc
            redis_client = redis_sync.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
            )

        runner = WorkerRunner(
            config=config,
            engine=worker_engine,
            get_db=session_factory,
            redis_client=redis_client,
        )
        restore_signals = _install_signal_handlers(runner)
    except Exception:
        if redis_client is not None:
            try:
                redis_client.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        worker_engine.dispose()
        raise

    try:
        await runner.run()
    finally:
        restore_signals()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logger.info("Starting standalone proctoring_engine.worker.")
    try:
        asyncio.run(_run_from_env())
    except KeyboardInterrupt:
        return 0
    return 0


__all__ = [
    "WorkerConfig",
    "WorkerRunner",
    "WorkerState",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
