"""Persistent snapshot store for :class:`SessionAggregator` state.

Keeps mutable escalation-ladder state (``_accumulated_score``, rolling
``_gaze_away_events`` UTC epoch timestamps, confirmation counters,
liveness/identity windows, and ``_*_fired`` flags) alive across Wi-Fi
drops, reconnects, and Kubernetes pod restarts.

Dual-store strategy:
1. Primary hot store: Redis key ``agg_state:{session_id}`` with TTL
   ``DEFAULT_AGG_STATE_TTL_SECONDS`` (6 hours — max exam duration plus
   safety buffer). Written synchronously from the ``FrameDispatcher``
   worker thread whenever the snapshot changes.
2. Fallback reconstruction: :func:`rehydrate_snapshot_from_db` rebuilds
   the snapshot from ``ExamSession.accumulated_medium_score``, ``Flag``,
   and ``TelemetryEvent`` rows in PostgreSQL whenever Redis misses (e.g.
   cache flush or pod restart).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.orm import Session

from proctoring_engine.fusion.aggregator import (
    PolicySnapshot,
    RULE_GAZE_AWAY_FREQUENCY,
    RULE_IDENTITY_CHECK_UNAVAILABLE,
    RULE_IDENTITY_MISMATCH,
    RULE_SECOND_PERSON,
)
from proctoring_engine.models import (
    ExamSession,
    Flag,
    FlagSeverity,
    ProctorReview,
    ReviewDecision,
    TelemetryEvent,
    TelemetryModality,
)


logger = logging.getLogger(__name__)

DEFAULT_AGG_STATE_KEY_PREFIX = "agg_state"
DEFAULT_AGG_STATE_TTL_SECONDS = 21600  # 6 hours (max exam + buffer)


@runtime_checkable
class AggregatorStateStore(Protocol):
    """Synchronous store contract used by ``FrameDispatcher`` and WS connect."""

    def load(self, session_id: str) -> dict[str, Any] | None:
        """Return the stored snapshot dict for ``session_id``, or ``None``."""

    def save(self, session_id: str, snapshot: dict[str, Any]) -> None:
        """Persist ``snapshot`` for ``session_id`` with the configured TTL."""


class InMemoryAggregatorStateStore:
    """Thread-safe, process-local :class:`AggregatorStateStore` for dev/tests."""

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_AGG_STATE_TTL_SECONDS,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def load(self, session_id: str) -> dict[str, Any] | None:
        if not session_id:
            return None
        now = self._clock()
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is None:
                return None
            raw, expires_at = entry
            if expires_at <= now:
                self._entries.pop(session_id, None)
                return None
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            logger.warning("Corrupt in-memory aggregator snapshot for %s.", session_id)
            return None
        return parsed if isinstance(parsed, dict) else None

    def save(self, session_id: str, snapshot: dict[str, Any]) -> None:
        if not session_id:
            return
        raw = json.dumps(
            snapshot, separators=(",", ":"), sort_keys=True, allow_nan=False
        )
        expires_at = self._clock() + self._ttl
        with self._lock:
            self._entries[session_id] = (raw, expires_at)


class RedisAggregatorStateStore:
    """Redis-backed :class:`AggregatorStateStore` using a sync ``redis.Redis``."""

    def __init__(
        self,
        client: object,
        ttl_seconds: int = DEFAULT_AGG_STATE_TTL_SECONDS,
        *,
        key_prefix: str = DEFAULT_AGG_STATE_KEY_PREFIX,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if not key_prefix:
            raise ValueError("key_prefix must be a non-empty string")
        self._client = client
        self._ttl = int(ttl_seconds)
        self._key_prefix = key_prefix

    def _key(self, session_id: str) -> str:
        return f"{self._key_prefix}:{session_id}"

    def load(self, session_id: str) -> dict[str, Any] | None:
        if not session_id:
            return None
        raw = self._client.get(self._key(session_id))  # type: ignore[attr-defined]
        if raw is None:
            return None
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            parsed = json.loads(raw)
        except (UnicodeDecodeError, ValueError, TypeError):
            logger.warning(
                "Corrupt Redis aggregator snapshot for session %s; ignoring.",
                session_id,
            )
            return None
        return parsed if isinstance(parsed, dict) else None

    def save(self, session_id: str, snapshot: dict[str, Any]) -> None:
        if not session_id:
            return
        raw = json.dumps(
            snapshot, separators=(",", ":"), sort_keys=True, allow_nan=False
        )
        self._client.set(  # type: ignore[attr-defined]
            self._key(session_id),
            raw,
            ex=self._ttl,
        )


def _to_epoch_ms(dt: datetime | None, fallback_ms: int) -> int:
    if dt is None:
        return fallback_ms
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def latest_overturned_review(
    db: Session,
    exam_session_id: object,
) -> tuple[str, datetime] | None:
    """Return ``(review_id, created_at)`` for the newest ``OVERTURNED``
    ``ProctorReview`` on ``exam_session_id``, or ``None``.
    """
    row = db.execute(
        select(ProctorReview.id, ProctorReview.created_at)
        .join(Flag, ProctorReview.flag_id == Flag.id)
        .where(
            Flag.exam_session_id == exam_session_id,
            ProctorReview.decision == ReviewDecision.OVERTURNED,
        )
        .order_by(ProctorReview.created_at.desc(), ProctorReview.id.desc())
        .limit(1)
    ).first()
    if row is None:
        return None
    return str(row[0]), row[1]


def clear_termination_flags_for_reinstate(
    snapshot: dict[str, Any],
    *,
    reinstate_id: str | None = None,
) -> dict[str, Any]:
    """Return a copy of ``snapshot`` with termination-fired state cleared.

    When a proctor overturns a termination and a ``REINSTATED`` student
    reconnects, leaving termination-fired flags (or the overturned rolling
    gaze/identity windows) intact would either permanently disable
    enforcement or immediately re-terminate on the very next frame.
    Callers should pass ``reinstate_id`` (the latest ``OVERTURNED``
    ``ProctorReview.id``) and invoke this helper only **once** per
    reinstate so subsequent Wi-Fi blips keep new streaks intact.
    ``accumulated_score`` and ``identity_unavailable_fired`` are preserved.
    """
    updated = dict(snapshot)
    updated["second_person_fired"] = False
    updated["consecutive_second_person_frames"] = 0
    updated["second_person_event_ids"] = []
    updated["gaze_termination_fired"] = False
    updated["gaze_off_start_ms"] = None
    updated["gaze_off_event_ids"] = []
    updated["gaze_away_events"] = []
    updated["identity_mismatch_fired"] = False
    updated["identity_window"] = []
    if reinstate_id is not None:
        updated["last_reinstate_id"] = reinstate_id
    return updated


def rehydrate_snapshot_from_db(
    db: Session,
    exam_session: ExamSession,
    *,
    policy: PolicySnapshot,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Reconstruct an aggregator snapshot from Postgres ``Flag`` and
    ``TelemetryEvent`` rows when Redis misses (cache flush / pod restart).

    Recovery notes:
    * Pre-warning gaze strikes (below ``gaze_warning_limit``) and unflagged
      partial ``second_person`` streaks live in Redis
      (``agg_state:{session_id}``) because ``FlagPersistenceWorker`` only
      persists ``TelemetryEvent`` rows attached to a raised ``Flag`` (and
      writes heavy frames as ``SYSTEM``/``heavy_frame_received``).
    * ``accumulated_score`` comes directly from
      ``ExamSession.accumulated_medium_score``.
    * Termination flags and ``gaze_away_events`` are scoped strictly after
      the latest ``OVERTURNED`` ``ProctorReview`` (if any) so an overturned
      termination does not immediately re-terminate after a cache flush.
    * ``Flag.detail["gaze_away_count"]`` acts as a guaranteed in-window
      floor for ``gaze_away_events`` when individual ``GAZE`` rows are
      absent.
    """
    current_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    window_start_ms = current_ms - policy.gaze_window_seconds * 1000

    overturned = latest_overturned_review(db, exam_session.id)
    last_reinstate_id: str | None = overturned[0] if overturned is not None else None
    reinstate_cutoff_ms: int | None = (
        _to_epoch_ms(overturned[1], current_ms) if overturned is not None else None
    )

    flags = db.execute(
        select(Flag)
        .where(Flag.exam_session_id == exam_session.id)
        .order_by(Flag.created_at.asc(), Flag.id.asc())
    ).scalars().all()

    second_person_fired = False
    gaze_termination_fired = False
    identity_mismatch_fired = False
    identity_unavailable_fired = False
    max_flag_gaze_count = 0
    latest_flag_gaze_ms = current_ms

    for flag in flags:
        flag_ms = _to_epoch_ms(flag.created_at, current_ms)
        after_reinstate = (
            reinstate_cutoff_ms is None or flag_ms > reinstate_cutoff_ms
        )
        if flag.rule_code == RULE_IDENTITY_CHECK_UNAVAILABLE:
            identity_unavailable_fired = True
        elif not after_reinstate:
            continue
        elif flag.rule_code == RULE_SECOND_PERSON:
            second_person_fired = True
        elif flag.rule_code == RULE_GAZE_AWAY_FREQUENCY:
            if flag.severity == FlagSeverity.CRITICAL:
                gaze_termination_fired = True
            if flag_ms >= window_start_ms:
                detail = flag.detail if isinstance(flag.detail, dict) else {}
                raw_count = detail.get("gaze_away_count")
                if (
                    isinstance(raw_count, int)
                    and not isinstance(raw_count, bool)
                    and raw_count >= max_flag_gaze_count
                ):
                    if raw_count > max_flag_gaze_count:
                        latest_flag_gaze_ms = flag_ms
                    else:
                        latest_flag_gaze_ms = max(latest_flag_gaze_ms, flag_ms)
                    max_flag_gaze_count = raw_count
        elif flag.rule_code == RULE_IDENTITY_MISMATCH:
            identity_mismatch_fired = True

    events = db.execute(
        select(TelemetryEvent)
        .where(
            TelemetryEvent.exam_session_id == exam_session.id,
            TelemetryEvent.modality.in_(
                [TelemetryModality.FACE, TelemetryModality.GAZE]
            ),
        )
        .order_by(TelemetryEvent.occurred_at.asc(), TelemetryEvent.id.asc())
    ).scalars().all()

    # Reconstruct trailing consecutive second_person confirmation streak.
    consecutive_second_person_frames = 0
    second_person_event_ids: list[str] = []
    if not second_person_fired:
        for ev in events:
            if ev.modality != TelemetryModality.FACE:
                continue
            ev_ms = _to_epoch_ms(ev.occurred_at, current_ms)
            if reinstate_cutoff_ms is not None and ev_ms <= reinstate_cutoff_ms:
                continue
            if ev.event_type == "second_person":
                consecutive_second_person_frames += 1
                second_person_event_ids.append(str(ev.id))
            elif ev.event_type in ("one_face", "no_face"):
                consecutive_second_person_frames = 0
                second_person_event_ids = []

    # Reconstruct in-window gaze-away events (UTC wall-clock epoch ms).
    gaze_away_events: list[dict[str, Any]] = []
    for ev in events:
        if ev.modality != TelemetryModality.GAZE:
            continue
        if ev.event_type != "off_screen":
            continue
        ev_ms = _to_epoch_ms(ev.occurred_at, current_ms)
        if reinstate_cutoff_ms is not None and ev_ms <= reinstate_cutoff_ms:
            continue
        if ev_ms >= window_start_ms:
            gaze_away_events.append(
                {
                    "started_at_ms": ev_ms,
                    "ended_at_ms": ev_ms,
                    "contributing_event_ids": [str(ev.id)],
                }
            )

    # Pad up to the highest in-window gaze_away_frequency flag count so a
    # cache flush never lowers a student's strike count below a persisted flag.
    if len(gaze_away_events) < max_flag_gaze_count:
        needed = max_flag_gaze_count - len(gaze_away_events)
        for _ in range(needed):
            gaze_away_events.append(
                {
                    "started_at_ms": latest_flag_gaze_ms,
                    "ended_at_ms": latest_flag_gaze_ms,
                    "contributing_event_ids": [],
                }
            )

    gaze_away_events.sort(key=lambda e: (e["ended_at_ms"], e["started_at_ms"]))

    out: dict[str, Any] = {
        "version": 1,
        "accumulated_score": max(
            0.0, float(exam_session.accumulated_medium_score or 0.0)
        ),
        "consecutive_second_person_frames": consecutive_second_person_frames,
        "second_person_event_ids": second_person_event_ids,
        "second_person_fired": second_person_fired,
        "gaze_off_start_ms": None,
        "gaze_off_event_ids": [],
        "gaze_away_events": gaze_away_events,
        "gaze_termination_fired": gaze_termination_fired,
        "liveness_spoof_run_length": 0,
        "liveness_window": [],
        "identity_mismatch_fired": identity_mismatch_fired,
        "identity_unavailable_fired": identity_unavailable_fired,
        "identity_window": [],
    }
    if last_reinstate_id is not None:
        out["last_reinstate_id"] = last_reinstate_id
    return out


__all__ = [
    "AggregatorStateStore",
    "DEFAULT_AGG_STATE_KEY_PREFIX",
    "DEFAULT_AGG_STATE_TTL_SECONDS",
    "InMemoryAggregatorStateStore",
    "RedisAggregatorStateStore",
    "clear_termination_flags_for_reinstate",
    "latest_overturned_review",
    "rehydrate_snapshot_from_db",
]
