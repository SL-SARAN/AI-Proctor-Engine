"""Transactional outbox delivery worker for outbound LMS callbacks.

Processes rows inserted into ``lms_delivery_outbox`` by
:func:`proctoring_engine.orchestration._state_machine.apply_transition`.

Two-phase claim-then-send design:
1. Short DB transaction selects due rows (``PENDING`` or
   ``FAILED_RETRYING`` with ``next_attempt_at <= now``) using
   ``FOR UPDATE SKIP LOCKED``, increments ``attempt_count``, extends
   ``next_attempt_at`` by a claim lease (``lease_seconds``, default 60s),
   and commits immediately — zero DB connections or row locks held during
   outbound HTTP.
2. Sends the JSON payload with ``Idempotency-Key: {session_id}:{transition_id}``.
3. Short DB transaction transitions status:
   - HTTP 2xx → ``DELIVERED`` (records ``delivered_at``, clears ``last_error``).
   - Non-2xx / transport error → ``FAILED_RETRYING`` with exponential backoff
     (``min(max_backoff, base_backoff * 2**(attempt_count - 1))``) or
     ``DEAD_LETTER`` once ``attempt_count >= max_attempts``.
   - Best-effort append of a ``TerminationDeliveryEvent(channel="lms")`` row
     when a ``TerminationRecord`` exists for the session.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Protocol, runtime_checkable

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from proctoring_engine.metrics import record_lms_delivery

from proctoring_engine.models import (
    DeliveryStatus,
    LmsDeliveryOutbox,
    LmsDeliveryStatus,
    TerminationDeliveryEvent,
    TerminationRecord,
)


logger = logging.getLogger(__name__)


class LmsDeliveryNotFoundError(Exception):
    """Raised when an outbox row ID does not exist."""


class LmsDeliveryAlreadyDeliveredError(Exception):
    """Raised when attempting to retry an already-DELIVERED outbox row."""


@dataclass(frozen=True, slots=True)
class LmsDeliveryResponse:
    """Result of one outbound LMS callback HTTP attempt."""

    status_code: int | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return (
            self.status_code is not None
            and 200 <= self.status_code < 300
            and self.error is None
        )


@runtime_checkable
class LmsDeliveryTransport(Protocol):
    """Injectable transport contract for LMS callback HTTP delivery."""

    def send(
        self,
        url: str,
        *,
        payload: dict[str, Any],
        idempotency_key: str,
    ) -> LmsDeliveryResponse:
        """Deliver ``payload`` to ``url`` with ``Idempotency-Key``."""


class HttpLmsDeliveryTransport:
    """Production HTTP transport backed by ``httpx.Client``."""

    def __init__(
        self,
        *,
        bearer_token: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._bearer_token = bearer_token
        self._timeout = timeout_seconds

    def send(
        self,
        url: str,
        *,
        payload: dict[str, Any],
        idempotency_key: str,
    ) -> LmsDeliveryResponse:
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key,
        }
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
        except Exception as exc:  # noqa: BLE001
            return LmsDeliveryResponse(
                status_code=None,
                error=str(exc)[:1024],
            )
        if 200 <= resp.status_code < 300:
            return LmsDeliveryResponse(status_code=resp.status_code)
        body_snippet = (resp.text or "").strip()[:512]
        msg = f"HTTP {resp.status_code}" + (f": {body_snippet}" if body_snippet else "")
        return LmsDeliveryResponse(
            status_code=resp.status_code,
            error=msg[:1024],
        )


@dataclass(frozen=True, slots=True)
class _ClaimedItem:
    outbox_id: uuid.UUID
    exam_session_id: uuid.UUID
    target_status: str
    idempotency_key: str
    payload: dict[str, Any]
    attempt_count: int
    max_attempts: int


def _normalize_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return _normalize_utc(parsed)


def _record_termination_lms_event(
    db: Session,
    *,
    exam_session_id: uuid.UUID,
    target_status: str,
    transition_occurred_at: datetime | None,
    status: DeliveryStatus,
    detail: str | None,
    occurred_at: datetime,
) -> None:
    """Append a ``TerminationDeliveryEvent(channel='lms')`` if a matching
    ``TerminationRecord`` exists for ``exam_session_id`` (best-effort)."""
    if target_status != "terminated":
        return
    stmt = select(TerminationRecord).where(
        TerminationRecord.exam_session_id == exam_session_id
    )
    if transition_occurred_at is not None:
        # Guard against attaching a delayed retry of an earlier termination
        # onto a newer re-termination record after REINSTATED -> TERMINATED.
        stmt = stmt.where(
            TerminationRecord.created_at
            <= transition_occurred_at + timedelta(seconds=5)
        )
    term = db.execute(
        stmt.order_by(
            TerminationRecord.created_at.desc(), TerminationRecord.id.desc()
        ).limit(1)
    ).scalar_one_or_none()
    if term is None:
        return
    db.add(
        TerminationDeliveryEvent(
            termination_record_id=term.id,
            channel="lms",
            status=status,
            detail=(detail[:512] if detail else None),
            occurred_at=occurred_at,
        )
    )


def process_due_lms_deliveries(
    get_db: Callable[[], Session],
    *,
    transport: LmsDeliveryTransport,
    callback_url: str,
    now: datetime | None = None,
    batch_size: int = 25,
    base_backoff_seconds: float = 5.0,
    max_backoff_seconds: float = 300.0,
    lease_seconds: float = 60.0,
    stop_event: threading.Event | None = None,
    on_heartbeat: Callable[[], None] | None = None,
) -> int:
    """Claim and deliver up to ``batch_size`` due LMS outbox rows.

    Returns the number of claimed rows processed in this pass.
    """
    claim_now = _normalize_utc(now)
    lease_until = claim_now + timedelta(seconds=lease_seconds)

    # Phase 1: reap exhausted crashed rows to DEAD_LETTER, then claim due rows
    # with FOR UPDATE SKIP LOCKED (never exceeding max_attempts).
    claimed: list[_ClaimedItem] = []
    db_claim = get_db()
    try:
        exhausted_rows = (
            db_claim.execute(
                select(LmsDeliveryOutbox)
                .where(
                    LmsDeliveryOutbox.status.in_(
                        [
                            LmsDeliveryStatus.PENDING,
                            LmsDeliveryStatus.FAILED_RETRYING,
                        ]
                    ),
                    LmsDeliveryOutbox.next_attempt_at <= claim_now,
                    LmsDeliveryOutbox.attempt_count >= LmsDeliveryOutbox.max_attempts,
                )
                .limit(batch_size)
                .with_for_update(skip_locked=True)
            )
            .scalars()
            .all()
        )
        for ex_row in exhausted_rows:
            ex_row.status = LmsDeliveryStatus.DEAD_LETTER
            ex_row.last_error = (
                ex_row.last_error
                or "exceeded max_attempts after worker crash or lease expiry"
            )[:1024]
            ex_row.updated_at = claim_now
        reaped_dead_letters = len(exhausted_rows)

        rows = (
            db_claim.execute(
                select(LmsDeliveryOutbox)
                .where(
                    LmsDeliveryOutbox.status.in_(
                        [
                            LmsDeliveryStatus.PENDING,
                            LmsDeliveryStatus.FAILED_RETRYING,
                        ]
                    ),
                    LmsDeliveryOutbox.next_attempt_at <= claim_now,
                    LmsDeliveryOutbox.attempt_count < LmsDeliveryOutbox.max_attempts,
                )
                .order_by(
                    LmsDeliveryOutbox.next_attempt_at.asc(),
                    LmsDeliveryOutbox.created_at.asc(),
                )
                .limit(batch_size)
                .with_for_update(skip_locked=True)
            )
            .scalars()
            .all()
        )
        for row in rows:
            row.attempt_count += 1
            row.next_attempt_at = lease_until
            row.updated_at = claim_now
            claimed.append(
                _ClaimedItem(
                    outbox_id=row.id,
                    exam_session_id=row.exam_session_id,
                    target_status=row.target_status,
                    idempotency_key=row.idempotency_key,
                    payload=dict(row.payload or {}),
                    attempt_count=row.attempt_count,
                    max_attempts=row.max_attempts,
                )
            )
        db_claim.commit()
        for _ in range(reaped_dead_letters):
            record_lms_delivery("dead_letter")
    except Exception:
        db_claim.rollback()
        raise
    finally:
        db_claim.close()

    # Phase 2 & 3: send outside DB lock, then persist outcome in a short tx.
    processed = 0
    for idx, item in enumerate(claimed):
        if stop_event is not None and stop_event.is_set():
            # Release unstarted claimed rows so another pod picks them up
            # immediately instead of waiting out the claim lease.
            release_now = _normalize_utc(now)
            remaining = claimed[idx:]
            db_rel = get_db()
            try:
                for rem in remaining:
                    row = db_rel.execute(
                        select(LmsDeliveryOutbox)
                        .where(LmsDeliveryOutbox.id == rem.outbox_id)
                        .with_for_update()
                    ).scalar_one_or_none()
                    if (
                        row is not None
                        and row.status != LmsDeliveryStatus.DELIVERED
                        and row.attempt_count == rem.attempt_count
                    ):
                        row.attempt_count = max(0, row.attempt_count - 1)
                        row.next_attempt_at = release_now
                        row.updated_at = release_now
                db_rel.commit()
            except Exception:
                db_rel.rollback()
                logger.warning(
                    "Failed to release %d unstarted LMS outbox claim(s) during shutdown.",
                    len(remaining),
                    exc_info=True,
                )
            finally:
                db_rel.close()
            break

        if on_heartbeat is not None:
            on_heartbeat()
        try:
            response = transport.send(
                callback_url,
                payload=item.payload,
                idempotency_key=item.idempotency_key,
            )
        except Exception as exc:  # noqa: BLE001
            response = LmsDeliveryResponse(
                status_code=None,
                error=str(exc)[:1024],
            )
        processed += 1

        finish_now = _normalize_utc(now)
        db_done = get_db()
        try:
            row = db_done.execute(
                select(LmsDeliveryOutbox)
                .where(LmsDeliveryOutbox.id == item.outbox_id)
                .with_for_update()
            ).scalar_one_or_none()
            if row is None:
                continue
            # Do not overwrite if a concurrent retry/worker already confirmed
            # delivery OR moved the row onto a newer attempt after lease expiry.
            if (
                row.status == LmsDeliveryStatus.DELIVERED
                or row.attempt_count != item.attempt_count
            ):
                continue
            transition_ts = _parse_iso_utc(item.payload.get("occurred_at"))
            row.last_http_status = response.status_code
            row.updated_at = finish_now
            if response.ok:
                row.status = LmsDeliveryStatus.DELIVERED
                row.delivered_at = finish_now
                row.last_error = None
                outcome_label = "delivered"
                _record_termination_lms_event(
                    db_done,
                    exam_session_id=item.exam_session_id,
                    target_status=item.target_status,
                    transition_occurred_at=transition_ts,
                    status=DeliveryStatus.ACKNOWLEDGED,
                    detail=f"HTTP {response.status_code}",
                    occurred_at=finish_now,
                )
            else:
                row.last_error = (response.error or "delivery failed")[:1024]
                if row.attempt_count >= row.max_attempts:
                    row.status = LmsDeliveryStatus.DEAD_LETTER
                    outcome_label = "dead_letter"
                    detail = f"dead_letter: {row.last_error}"
                else:
                    row.status = LmsDeliveryStatus.FAILED_RETRYING
                    outcome_label = "failed_retrying"
                    delay = min(
                        max_backoff_seconds,
                        base_backoff_seconds * (2 ** max(0, row.attempt_count - 1)),
                    )
                    row.next_attempt_at = finish_now + timedelta(seconds=delay)
                    detail = f"retry in {delay:.0f}s: {row.last_error}"
                _record_termination_lms_event(
                    db_done,
                    exam_session_id=item.exam_session_id,
                    target_status=item.target_status,
                    transition_occurred_at=transition_ts,
                    status=DeliveryStatus.FAILED,
                    detail=detail,
                    occurred_at=finish_now,
                )
            db_done.commit()
            record_lms_delivery(outcome_label)
        except Exception:
            db_done.rollback()
            logger.exception(
                "Failed to persist LMS delivery outcome for outbox %s.",
                item.outbox_id,
            )
        finally:
            db_done.close()

    return processed


def list_lms_deliveries_for_session(
    db: Session,
    exam_session_id: uuid.UUID,
) -> list[LmsDeliveryOutbox]:
    """Return all LMS outbox records for a session (newest first)."""
    return list(
        db.execute(
            select(LmsDeliveryOutbox)
            .where(LmsDeliveryOutbox.exam_session_id == exam_session_id)
            .order_by(
                LmsDeliveryOutbox.created_at.desc(),
                LmsDeliveryOutbox.id.desc(),
            )
        )
        .scalars()
        .all()
    )


def retry_lms_delivery(
    db: Session,
    outbox_id: uuid.UUID,
    *,
    now: datetime | None = None,
) -> LmsDeliveryOutbox:
    """Manually re-queue a ``PENDING``, ``FAILED_RETRYING``, or ``DEAD_LETTER``
    LMS outbox row for immediate pickup while preserving prior attempt history.
    """
    retry_now = _normalize_utc(now)
    try:
        row = db.execute(
            select(LmsDeliveryOutbox)
            .where(LmsDeliveryOutbox.id == outbox_id)
            .with_for_update()
        ).scalar_one_or_none()
        if row is None:
            raise LmsDeliveryNotFoundError(f"outbox row {outbox_id!s} not found")
        if row.status == LmsDeliveryStatus.DELIVERED:
            raise LmsDeliveryAlreadyDeliveredError(
                f"outbox row {outbox_id!s} is already delivered"
            )
        row.status = LmsDeliveryStatus.PENDING
        row.next_attempt_at = retry_now
        if row.attempt_count >= row.max_attempts:
            row.max_attempts = row.attempt_count + 1
        row.updated_at = retry_now
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(row)
    return row


class LmsDeliveryWorker:
    """Background polling thread that drains due ``lms_delivery_outbox`` rows."""

    def __init__(
        self,
        *,
        get_db: Callable[[], Session],
        transport: LmsDeliveryTransport,
        callback_url: str,
        poll_interval_seconds: float = 2.0,
        batch_size: int = 25,
        base_backoff_seconds: float = 5.0,
        max_backoff_seconds: float = 300.0,
    ) -> None:
        self._get_db = get_db
        self._transport = transport
        self._callback_url = callback_url
        self._poll_interval = poll_interval_seconds
        self._batch_size = batch_size
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="LmsDeliveryWorker",
            daemon=True,
        )
        self._thread.start()
        logger.info("LmsDeliveryWorker started for %s.", self._callback_url)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        logger.info("LmsDeliveryWorker stopped.")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                count = process_due_lms_deliveries(
                    self._get_db,
                    transport=self._transport,
                    callback_url=self._callback_url,
                    batch_size=self._batch_size,
                    base_backoff_seconds=self._base_backoff,
                    max_backoff_seconds=self._max_backoff,
                )
            except Exception:
                logger.exception("LmsDeliveryWorker poll failed.")
                count = 0
            if count == 0:
                self._stop_event.wait(self._poll_interval)


__all__ = [
    "HttpLmsDeliveryTransport",
    "LmsDeliveryAlreadyDeliveredError",
    "LmsDeliveryNotFoundError",
    "LmsDeliveryResponse",
    "LmsDeliveryTransport",
    "LmsDeliveryWorker",
    "list_lms_deliveries_for_session",
    "process_due_lms_deliveries",
    "retry_lms_delivery",
]
