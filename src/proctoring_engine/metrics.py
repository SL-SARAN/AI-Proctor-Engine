"""Prometheus operational telemetry with strictly bounded label cardinality.

Invariant: NEVER pass unbounded identifiers (``session_id``, ``participant_id``,
``flag_id``, ``attempt_reference``, ``exam_reference``) as Prometheus labels.
All helper functions below normalize label values into small fixed sets so
TSDB memory remains bounded at thousands of concurrent sessions.
"""

from __future__ import annotations

import hmac
import queue
import threading
import weakref
from typing import Final

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    REGISTRY,
    generate_latest,
)

# Strictly bounded label allowlists.
_ALLOWED_MODALITIES: Final[frozenset[str]] = frozenset(
    {
        "face_presence",
        "head_pose_gaze",
        "object_detection",
        "identity_match",
        "liveness",
        "audio_vad",
        "browser_event",
    }
)
_ALLOWED_RULE_CODES: Final[frozenset[str]] = frozenset(
    {
        "second_person",
        "gaze_away_frequency",
        "accumulated_score",
        "object_detected",
        "book_detected",
        "browser_event",
        "liveness_check_failed",
        "identity_mismatch",
        "identity_check_unavailable",
        "audio_anomaly",
    }
)
_ALLOWED_TARGET_STATUSES: Final[frozenset[str]] = frozenset(
    {"pending", "active", "completed", "terminated", "under_review", "reinstated"}
)
_ALLOWED_LMS_OUTCOMES: Final[frozenset[str]] = frozenset(
    {"delivered", "failed_retrying", "dead_letter"}
)
_ALLOWED_CLOSE_CODES: Final[frozenset[str]] = frozenset(
    {
        "1000",
        "1001",
        "1006",
        "1011",
        "4001",
        "4002",
        "4003",
        "4004",
        "4005",
        "4006",
        "4007",
        "4008",
        "4009",
        "4010",
    }
)
_LATENCY_BUCKETS: Final[tuple[float, ...]] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)

# ---- WebSocket & session lifecycle -----------------------------------------
WS_ACTIVE_CONNECTIONS = Gauge(
    "proctoring_ws_active_connections",
    "Number of active validated /ws exam sessions on this process.",
)
WS_CLOSES_TOTAL = Counter(
    "proctoring_ws_closes_total",
    "Total WebSocket close frames initiated by the server, grouped by close code.",
    labelnames=("code",),
)
SESSION_TRANSITIONS_TOTAL = Counter(
    "proctoring_session_transitions_total",
    "Total successful ExamSession state transitions, grouped by target status.",
    labelnames=("target_status",),
)
APPLY_TRANSITION_DURATION_SECONDS = Histogram(
    "proctoring_apply_transition_duration_seconds",
    "Latency of apply_transition including SELECT ... FOR UPDATE lock wait.",
    buckets=_LATENCY_BUCKETS,
)

# ---- Inference & flag pipeline ---------------------------------------------
FRAMES_PROCESSED_TOTAL = Counter(
    "proctoring_frames_processed_total",
    "Total telemetry/frame units processed, grouped by modality.",
    labelnames=("modality",),
)
INFERENCE_DURATION_SECONDS = Histogram(
    "proctoring_inference_duration_seconds",
    "Per-modality inference execution latency in seconds.",
    labelnames=("modality",),
    buckets=_LATENCY_BUCKETS,
)
FLAGS_EMITTED_TOTAL = Counter(
    "proctoring_flags_emitted_total",
    "Total flags emitted by the fusion aggregator, grouped by rule code.",
    labelnames=("rule_code",),
)

# ---- LMS outbox & persistence ----------------------------------------------
LMS_DELIVERIES_TOTAL = Counter(
    "proctoring_lms_deliveries_total",
    "Total LMS outbox delivery attempts finalized, grouped by outcome.",
    labelnames=("outcome",),
)
FLAG_PERSISTENCE_QUEUE_DEPTH = Gauge(
    "proctoring_flag_persistence_queue_depth",
    "Current total queued PersistedFlag items across live FrameDispatchers.",
)

# WeakSet ensures GC'd dispatchers never cause gauge drift or memory leaks.
_queues_lock = threading.Lock()
_active_flag_queues: "weakref.WeakSet[queue.Queue[object]]" = weakref.WeakSet()


def register_flag_queue(q: "queue.Queue[object]") -> None:
    """Register a dispatcher's ``flag_decisions`` queue for scrape-time depth reporting."""
    with _queues_lock:
        _active_flag_queues.add(q)


def unregister_flag_queue(q: "queue.Queue[object]") -> None:
    """Remove a dispatcher's ``flag_decisions`` queue on stop/cleanup."""
    with _queues_lock:
        _active_flag_queues.discard(q)


def refresh_dynamic_gauges() -> None:
    """Recompute scrape-time gauges directly from live in-process queues."""
    with _queues_lock:
        queues = list(_active_flag_queues)
    depth = sum(max(0, q.qsize()) for q in queues)
    FLAG_PERSISTENCE_QUEUE_DEPTH.set(depth)


def _normalize(value: str, allowed: frozenset[str]) -> str:
    return value if value in allowed else "other"


def record_ws_close(code: int | str) -> None:
    """Increment ``proctoring_ws_closes_total`` with a bounded code label."""
    WS_CLOSES_TOTAL.labels(code=_normalize(str(code), _ALLOWED_CLOSE_CODES)).inc()


def record_session_transition(
    target_status: str,
    duration_seconds: float,
    *,
    succeeded: bool = True,
) -> None:
    """Observe ``apply_transition`` latency and (when successful) count target status."""
    APPLY_TRANSITION_DURATION_SECONDS.observe(max(0.0, duration_seconds))
    if succeeded:
        SESSION_TRANSITIONS_TOTAL.labels(
            target_status=_normalize(target_status, _ALLOWED_TARGET_STATUSES)
        ).inc()


def record_frame_processed(modality: str) -> None:
    """Increment ``proctoring_frames_processed_total`` for ``modality``."""
    FRAMES_PROCESSED_TOTAL.labels(
        modality=_normalize(modality, _ALLOWED_MODALITIES)
    ).inc()


def record_inference_duration(modality: str, duration_seconds: float) -> None:
    """Record execution latency and count one processed unit for ``modality``."""
    label = _normalize(modality, _ALLOWED_MODALITIES)
    FRAMES_PROCESSED_TOTAL.labels(modality=label).inc()
    INFERENCE_DURATION_SECONDS.labels(modality=label).observe(
        max(0.0, duration_seconds)
    )


def record_flag_emitted(rule_code: str) -> None:
    """Increment ``proctoring_flags_emitted_total`` with a bounded rule_code label."""
    FLAGS_EMITTED_TOTAL.labels(
        rule_code=_normalize(rule_code, _ALLOWED_RULE_CODES)
    ).inc()


def record_lms_delivery(outcome: str) -> None:
    """Increment ``proctoring_lms_deliveries_total`` with a bounded outcome label."""
    LMS_DELIVERIES_TOTAL.labels(
        outcome=_normalize(outcome, _ALLOWED_LMS_OUTCOMES)
    ).inc()


def is_metrics_authorized(
    authorization_header: str | None,
    expected_token: str | None,
) -> bool:
    """Validate optional Bearer auth for ``/metrics`` in constant time."""
    if not expected_token:
        return True
    if not authorization_header:
        return False
    scheme, sep, token = authorization_header.strip().partition(" ")
    if sep != " " or scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(token.strip().encode("utf-8"), expected_token.encode("utf-8"))


def render_metrics(
    registry: CollectorRegistry = REGISTRY,
) -> tuple[bytes, str]:
    """Refresh dynamic gauges and serialize metrics in Prometheus text format."""
    if registry is REGISTRY:
        refresh_dynamic_gauges()
    return generate_latest(registry), CONTENT_TYPE_LATEST


__all__ = [
    "APPLY_TRANSITION_DURATION_SECONDS",
    "FLAG_PERSISTENCE_QUEUE_DEPTH",
    "FLAGS_EMITTED_TOTAL",
    "FRAMES_PROCESSED_TOTAL",
    "INFERENCE_DURATION_SECONDS",
    "LMS_DELIVERIES_TOTAL",
    "SESSION_TRANSITIONS_TOTAL",
    "WS_ACTIVE_CONNECTIONS",
    "WS_CLOSES_TOTAL",
    "is_metrics_authorized",
    "record_flag_emitted",
    "record_frame_processed",
    "record_inference_duration",
    "record_lms_delivery",
    "record_session_transition",
    "record_ws_close",
    "refresh_dynamic_gauges",
    "register_flag_queue",
    "render_metrics",
    "unregister_flag_queue",
]
