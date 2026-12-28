"""Per-session fusion aggregator.

One ``SessionAggregator`` instance per active ``ExamSession``.  It
holds whatever short-lived state each escalation rule needs (the gaze
rolling-window counter, the second-person confirmation-frame counter,
the accumulated medium score) and emits ``FlagDecision`` objects.

**This is working state only.**  Outcomes (confirmed ``Flag`` rows)
are persisted by the orchestration layer, not here.  A reasonable home
for this in production is an in-memory dict keyed by
``exam_session_id``; at scale, a Redis-backed structure.

The aggregator **never hardcodes a threshold** — every limit, window,
and weight comes from the ``PolicyConfig`` snapshot bound to the
session at launch time, passed in via the ``PolicySnapshot`` frozen
dataclass at construction.

The aggregator **never touches the database** — it receives typed
``InferenceResult`` objects and returns ``FlagDecision`` objects.
The orchestration layer is responsible for:

1. Creating immutable ``Flag`` + ``FlagTelemetryEvent`` rows.
2. Firing the kill-switch when ``FlagDecision.triggered_termination``.
3. Updating ``ExamSession.accumulated_medium_score`` by the delta.

Design doc: ``docs/05-fusion-flagging-engine-design.md``.
"""

from __future__ import annotations

import collections
import logging
import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Collection, Final

from proctoring_engine.inference._types import (
    AudioVadResult,
    BrowserEventResult,
    ConfidenceInterval,
    FacePresenceResult,
    HeadPoseGazeResult,
    IdentityMatchResult,
    LivenessResult,
    ObjectDetectionResult,
)
from proctoring_engine.fusion._types import FlagDecision, GazeAwayEvent
from proctoring_engine.fusion.book_severity import (
    BOOK_FLAG_SEVERITY,
    BOOK_RULE_CODE,
    should_flag_book,
)
from proctoring_engine.fusion.exemptions import (
    SUPPRESSED_SEVERITY,
    ExemptionRecord,
    find_matching_exemption,
)
from proctoring_engine.models import LivenessAction, MediumScoreAction


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rule codes (matches Flag.rule_code in the ORM)
# ---------------------------------------------------------------------------

RULE_SECOND_PERSON: Final[str] = "second_person"
RULE_GAZE_AWAY_FREQUENCY: Final[str] = "gaze_away_frequency"
RULE_ACCUMULATED_SCORE: Final[str] = "accumulated_score"
RULE_OBJECT_DETECTED: Final[str] = "object_detected"
RULE_BROWSER_EVENT: Final[str] = "browser_event"
RULE_LIVENESS_CHECK_FAILED: Final[str] = "liveness_check_failed"
RULE_IDENTITY_MISMATCH: Final[str] = "identity_mismatch"
RULE_IDENTITY_CHECK_UNAVAILABLE: Final[str] = "identity_check_unavailable"
RULE_AUDIO_ANOMALY: Final[str] = "audio_anomaly"

# Severity constants (match FlagSeverity enum values)
_CRITICAL: Final[str] = "critical"
_MEDIUM: Final[str] = "medium"

# Browser event types that contribute to the accumulated score
_BROWSER_ACCUMULATION_EVENTS: Final[frozenset[str]] = frozenset({
    "visibilitychange",
    "blur",
})

# Browser event types that are purely diagnostic/lifecycle telemetry and must
# never emit MEDIUM proctoring flags (e.g. healthy microphone 'ready' / 'unmute').
_NON_FLAGGING_BROWSER_EVENTS: Final[frozenset[str]] = frozenset({
    "audio_status",
})


# ---------------------------------------------------------------------------
# PolicySnapshot — frozen config from the session's PolicyConfig row
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    """Immutable snapshot of the policy thresholds for one session.

    Every field maps 1:1 to a ``PolicyConfig`` column.  The
    aggregator reads these at every evaluation step; they never change
    during a session.  The constructor does not validate — the schema
    constraints on ``PolicyConfig`` have already done that.
    """

    terminate_on_second_face: bool = True
    second_face_confirmation_frames: int = 3

    gaze_min_duration_ms: int = 800
    gaze_window_seconds: int = 300
    gaze_warning_limit: int = 3
    gaze_termination_limit: int = 8

    medium_score_termination_threshold: float = 10.0
    medium_score_action: MediumScoreAction = MediumScoreAction.AUTO_TERMINATE

    liveness_check_enabled: bool = False
    liveness_check_action: LivenessAction | None = None
    liveness_score_threshold: float = 0.5
    liveness_confirmation_frames: int = 3

    identity_similarity_threshold: float = 0.6
    identity_confirmation_frames: int = 3

    audio_noise_floor_dbfs: float = -30.0
    audio_speech_ratio_threshold: float = 0.3

    # Per-rule-code weight for the accumulated-score path.
    # Keys are ``Flag.rule_code`` values; values are the weight
    # added to ``ExamSession.accumulated_medium_score`` when that
    # rule fires a ``MEDIUM`` flag.  Default: every MEDIUM flag
    # adds 1.0 regardless of rule code.
    score_weights: dict[str, float] = field(default_factory=dict)

    def weight_for(self, rule_code: str) -> float:
        """Return the weight for a given rule code (default 1.0)."""
        return self.score_weights.get(rule_code, 1.0)

    @classmethod
    def default_hardcoded(cls) -> "PolicySnapshot":
        # Used when ``USE_HARDCODED_POLICY=true`` (local dev/tests).
        # The boot guard in ``config.assert_policy_config_safe`` forbids
        # ``USE_HARDCODED_POLICY=true`` in staging/prod; when false, the
        # WebSocket handshake loads ``PolicyConfig`` via
        # ``fusion.policy_store.load_policy_snapshot_for_session``.
        return cls(
            terminate_on_second_face=True,
            second_face_confirmation_frames=3,
            gaze_min_duration_ms=800,
            gaze_window_seconds=300,
            gaze_warning_limit=3,
            gaze_termination_limit=8,
            medium_score_termination_threshold=10.0,
            medium_score_action=MediumScoreAction.AUTO_TERMINATE,
            liveness_check_enabled=False,
            liveness_check_action=None,
            liveness_score_threshold=0.5,
            liveness_confirmation_frames=3,
            identity_similarity_threshold=0.6,
            identity_confirmation_frames=3,
            audio_noise_floor_dbfs=-30.0,
            audio_speech_ratio_threshold=0.3,
        )

    @classmethod
    def from_orm(cls, policy: Any) -> "PolicySnapshot":
        """Build an immutable ``PolicySnapshot`` from a ``PolicyConfig`` row."""
        extra = getattr(policy, "extra_rules", None)
        raw_weights = extra.get("score_weights") if isinstance(extra, dict) else None
        score_weights: dict[str, float] = {}
        if isinstance(raw_weights, dict):
            for k, v in raw_weights.items():
                if (
                    isinstance(k, str)
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                ):
                    score_weights[k] = float(v)

        raw_med = policy.medium_score_action
        med_action = (
            raw_med
            if isinstance(raw_med, MediumScoreAction)
            else MediumScoreAction(str(raw_med))
        )
        raw_live = policy.liveness_check_action
        live_action = (
            None
            if raw_live is None
            else (
                raw_live
                if isinstance(raw_live, LivenessAction)
                else LivenessAction(str(raw_live))
            )
        )
        return cls(
            terminate_on_second_face=bool(policy.terminate_on_second_face),
            second_face_confirmation_frames=int(
                policy.second_face_confirmation_frames
            ),
            gaze_min_duration_ms=int(policy.gaze_min_duration_ms),
            gaze_window_seconds=int(policy.gaze_window_seconds),
            gaze_warning_limit=int(policy.gaze_warning_limit),
            gaze_termination_limit=int(policy.gaze_termination_limit),
            medium_score_termination_threshold=float(
                policy.medium_score_termination_threshold
            ),
            medium_score_action=med_action,
            liveness_check_enabled=bool(policy.liveness_check_enabled),
            liveness_check_action=live_action,
            liveness_score_threshold=float(policy.liveness_score_threshold),
            liveness_confirmation_frames=int(policy.liveness_confirmation_frames),
            identity_similarity_threshold=float(
                policy.identity_similarity_threshold
            ),
            identity_confirmation_frames=int(policy.identity_confirmation_frames),
            audio_noise_floor_dbfs=float(policy.audio_noise_floor_dbfs),
            audio_speech_ratio_threshold=float(policy.audio_speech_ratio_threshold),
            score_weights=score_weights,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this snapshot to a JSON-safe dictionary."""
        return {
            "terminate_on_second_face": bool(self.terminate_on_second_face),
            "second_face_confirmation_frames": int(
                self.second_face_confirmation_frames
            ),
            "gaze_min_duration_ms": int(self.gaze_min_duration_ms),
            "gaze_window_seconds": int(self.gaze_window_seconds),
            "gaze_warning_limit": int(self.gaze_warning_limit),
            "gaze_termination_limit": int(self.gaze_termination_limit),
            "medium_score_termination_threshold": float(
                self.medium_score_termination_threshold
            ),
            "medium_score_action": self.medium_score_action.value,
            "liveness_check_enabled": bool(self.liveness_check_enabled),
            "liveness_check_action": (
                self.liveness_check_action.value
                if self.liveness_check_action is not None
                else None
            ),
            "liveness_score_threshold": float(self.liveness_score_threshold),
            "liveness_confirmation_frames": int(self.liveness_confirmation_frames),
            "identity_similarity_threshold": float(
                self.identity_similarity_threshold
            ),
            "identity_confirmation_frames": int(self.identity_confirmation_frames),
            "audio_noise_floor_dbfs": float(self.audio_noise_floor_dbfs),
            "audio_speech_ratio_threshold": float(self.audio_speech_ratio_threshold),
            "score_weights": {
                str(k): float(v) for k, v in self.score_weights.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicySnapshot":
        """Deserialize a snapshot produced by :meth:`to_dict`."""
        raw_weights = data.get("score_weights") or {}
        if not isinstance(raw_weights, dict):
            raise ValueError("score_weights must be a dict")
        score_weights: dict[str, float] = {}
        for k, v in raw_weights.items():
            if (
                not isinstance(k, str)
                or not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(float(v))
            ):
                raise ValueError(f"invalid score_weights entry: {k!r}={v!r}")
            score_weights[k] = float(v)
        raw_live = data.get("liveness_check_action")
        return cls(
            terminate_on_second_face=bool(data["terminate_on_second_face"]),
            second_face_confirmation_frames=int(
                data["second_face_confirmation_frames"]
            ),
            gaze_min_duration_ms=int(data["gaze_min_duration_ms"]),
            gaze_window_seconds=int(data["gaze_window_seconds"]),
            gaze_warning_limit=int(data["gaze_warning_limit"]),
            gaze_termination_limit=int(data["gaze_termination_limit"]),
            medium_score_termination_threshold=float(
                data["medium_score_termination_threshold"]
            ),
            medium_score_action=MediumScoreAction(data["medium_score_action"]),
            liveness_check_enabled=bool(data["liveness_check_enabled"]),
            liveness_check_action=(
                LivenessAction(raw_live) if raw_live is not None else None
            ),
            liveness_score_threshold=float(data["liveness_score_threshold"]),
            liveness_confirmation_frames=int(data["liveness_confirmation_frames"]),
            identity_similarity_threshold=float(
                data["identity_similarity_threshold"]
            ),
            identity_confirmation_frames=int(data["identity_confirmation_frames"]),
            audio_noise_floor_dbfs=float(data["audio_noise_floor_dbfs"]),
            audio_speech_ratio_threshold=float(data["audio_speech_ratio_threshold"]),
            score_weights=score_weights,
        )


# ---------------------------------------------------------------------------
# SessionContext — session-level metadata the aggregator needs
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SessionContext:
    """Session-level metadata the aggregator reads but never mutates.

    This is the denormalised subset of ``ExamSession`` + its relations
    that the aggregator needs.  The orchestration layer constructs it
    once at WebSocket connect and passes it into the aggregator.
    """

    exam_session_id: uuid.UUID
    participant_id: uuid.UUID
    exam_reference: str
    policy_config_id: uuid.UUID

    # From ExamSession (string enum value matching ReferenceMaterialPolicy:
    # "closed_book", "open_book", or "specific_list").
    allowed_reference_materials: str = "closed_book"
    permitted_material_details: dict[str, Any] = field(default_factory=dict)

    # Pre-loaded accommodation exemptions for this participant (immutable default).
    exemptions: Collection[ExemptionRecord] = field(default_factory=frozenset)

    # Optional enrollment embedding for identity matching.
    enrollment_embedding: list[float] | None = None

    # PolicySnapshot resolved at /ws session initialization so downstream
    # evaluators never need to read module-level policy constants.
    policy_snapshot: PolicySnapshot | None = None


# ---------------------------------------------------------------------------
# SessionAggregator
# ---------------------------------------------------------------------------

class SessionAggregator:
    """Per-session stateful fusion aggregator.

    Constructed once per active ``ExamSession`` and receives typed
    inference results as they arrive.  Returns zero or more
    ``FlagDecision`` objects per call.

    **Thread safety:** not thread-safe.  The WebSocket handler is
    single-reader-per-session, so this is fine.  If the architecture
    changes to multi-reader, the caller must synchronise.

    Parameters
    ----------
    policy:
        Frozen policy thresholds from ``PolicyConfig``.
    context:
        Session-level metadata (IDs, reference-material policy,
        exemptions).
    """

    def __init__(
        self,
        *,
        policy: PolicySnapshot,
        context: SessionContext,
    ) -> None:
        self._policy = policy
        self._ctx = context

        # --- Path 1: second-person confirmation counter ---
        self._consecutive_second_person_frames: int = 0
        self._second_person_event_ids: list[uuid.UUID] = []
        self._second_person_fired: bool = False

        # --- Path 2: gaze state machine ---
        # Current off-screen streak (reset on on_screen)
        self._gaze_off_start_ms: int | None = None
        self._gaze_off_event_ids: list[uuid.UUID] = []
        # Completed GazeAwayEvents within the rolling window
        self._gaze_away_events: collections.deque[GazeAwayEvent] = (
            collections.deque()
        )
        self._gaze_termination_fired: bool = False

        # --- Path 3: accumulated score ---
        self._accumulated_score: float = 0.0

        # --- Path 4: liveness / anti-spoofing ---
        self._liveness_window: collections.deque[LivenessResult] = collections.deque()
        self._liveness_event_ids_window: collections.deque[uuid.UUID] = collections.deque()
        # Run length of consecutive spoof frames since the last real
        # frame (or session start). Fires when this is a multiple of
        # ``liveness_confirmation_frames`` and the window is full of
        # spoof frames. A real frame resets this to 0.
        self._liveness_spoof_run_length: int = 0

        # --- Path 5: identity match ---
        self._identity_window: collections.deque[IdentityMatchResult] = collections.deque()
        self._identity_event_ids_window: collections.deque[uuid.UUID] = collections.deque()
        self._identity_mismatch_fired: bool = False
        self._identity_unavailable_fired: bool = False

        # --- Path 6: audio ---
        # Audio anomalies just accumulate score, they don't have a multi-frame
        # window here (the audio chunk itself is already a window).

        # Tracks the latest OVERTURNED ProctorReview.id whose reinstate
        # cleared termination flags/windows so subsequent reconnects while
        # still REINSTATED do not wipe newly accumulated strikes.
        self._last_reinstate_id: str | None = None

    # -- Accessors for testing / observability --

    @property
    def accumulated_score(self) -> float:
        """Current accumulated medium score."""
        return self._accumulated_score

    @property
    def gaze_away_count_in_window(self) -> int:
        """Current rolling-window gaze-away event count."""
        return len(self._gaze_away_events)

    @property
    def consecutive_second_person_frames(self) -> int:
        """Current consecutive second-person frame count."""
        return self._consecutive_second_person_frames

    @property
    def second_person_fired(self) -> bool:
        """Whether the zero-tolerance second-person flag has fired."""
        return self._second_person_fired

    @property
    def gaze_termination_fired(self) -> bool:
        """Whether the gaze-away termination flag has fired."""
        return self._gaze_termination_fired

    @property
    def identity_mismatch_fired(self) -> bool:
        """Whether the identity-mismatch termination flag has fired."""
        return self._identity_mismatch_fired

    @property
    def identity_unavailable_fired(self) -> bool:
        """Whether the identity-unavailable mandatory-review flag has fired."""
        return self._identity_unavailable_fired

    @property
    def liveness_spoof_run_length(self) -> int:
        """Current consecutive spoof frame run length."""
        return self._liveness_spoof_run_length

    # -- Snapshot serialization / rehydration (cross-pod safe) --

    def to_snapshot(self) -> dict[str, Any]:
        """Serialize all mutable aggregator state to a JSON-safe dict.

        Rolling-window timestamps (``gaze_off_start_ms`` and
        ``GazeAwayEvent.{started_at_ms, ended_at_ms}``) are UTC
        wall-clock epoch milliseconds so they remain meaningful when
        rehydrated on a different pod/process after a reconnect.
        """
        return {
            "version": 1,
            "accumulated_score": float(self._accumulated_score),
            "consecutive_second_person_frames": int(
                self._consecutive_second_person_frames
            ),
            "second_person_event_ids": [
                str(eid) for eid in self._second_person_event_ids
            ],
            "second_person_fired": bool(self._second_person_fired),
            "gaze_off_start_ms": (
                int(self._gaze_off_start_ms)
                if self._gaze_off_start_ms is not None
                else None
            ),
            "gaze_off_event_ids": [
                str(eid) for eid in self._gaze_off_event_ids
            ],
            "gaze_away_events": [
                {
                    "started_at_ms": int(ev.started_at_ms),
                    "ended_at_ms": int(ev.ended_at_ms),
                    "contributing_event_ids": [
                        str(eid) for eid in ev.contributing_event_ids
                    ],
                }
                for ev in self._gaze_away_events
            ],
            "gaze_termination_fired": bool(self._gaze_termination_fired),
            "liveness_spoof_run_length": int(self._liveness_spoof_run_length),
            "liveness_window": [
                {
                    "is_real": bool(res.is_real),
                    "lower": float(res.confidence.lower),
                    "score": float(res.confidence.score),
                    "upper": float(res.confidence.upper),
                    "event_id": str(eid),
                }
                for res, eid in zip(
                    self._liveness_window, self._liveness_event_ids_window
                )
            ],
            "identity_mismatch_fired": bool(self._identity_mismatch_fired),
            "identity_unavailable_fired": bool(
                self._identity_unavailable_fired
            ),
            "identity_window": [
                {
                    "similarity": float(res.similarity),
                    "lower": float(res.confidence.lower),
                    "score": float(res.confidence.score),
                    "upper": float(res.confidence.upper),
                    "event_id": str(eid),
                }
                for res, eid in zip(
                    self._identity_window, self._identity_event_ids_window
                )
            ],
            **(
                {"last_reinstate_id": self._last_reinstate_id}
                if self._last_reinstate_id is not None
                else {}
            ),
        }

    def from_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore mutable aggregator state from a dict produced by
        :meth:`to_snapshot` (or Postgres fallback reconstruction).

        All numeric/bool/UUID fields are strictly validated so corrupt
        entries (``NaN``, ``inf``, ``bool``-as-number, ``"false"`` strings,
        or wrong types) never crash handshake or invert enforcement flags.
        """
        if not isinstance(snapshot, dict):
            logger.warning("Ignoring non-dict aggregator snapshot.")
            return

        def _safe_float(raw: Any, default: float = 0.0) -> float:
            if isinstance(raw, bool) or raw is None:
                return default
            try:
                val = float(raw)
            except (ValueError, TypeError):
                return default
            if not math.isfinite(val):
                return default
            return val

        def _safe_int(raw: Any, default: int = 0) -> int:
            if isinstance(raw, bool) or raw is None:
                return default
            if isinstance(raw, float) and not math.isfinite(raw):
                return default
            try:
                return int(raw)
            except (ValueError, TypeError):
                return default

        def _safe_bool(raw: Any, default: bool = False) -> bool:
            if isinstance(raw, bool):
                return raw
            return default

        def _parse_uuids(raw: Any) -> list[uuid.UUID]:
            out: list[uuid.UUID] = []
            if not isinstance(raw, list):
                return out
            for item in raw:
                try:
                    out.append(uuid.UUID(str(item)))
                except (ValueError, TypeError):
                    logger.warning(
                        "Skipping malformed UUID %r in aggregator snapshot.",
                        item,
                    )
            return out

        def _clamp01(raw: Any, default: float = 0.0) -> float:
            return max(0.0, min(1.0, _safe_float(raw, default)))

        def _parse_interval(item: dict[str, Any], default: float = 0.0) -> ConfidenceInterval:
            score = _clamp01(item.get("score"), default)
            lower = min(score, _clamp01(item.get("lower"), score))
            upper = max(score, _clamp01(item.get("upper"), score))
            return ConfidenceInterval(lower=lower, score=score, upper=upper)

        self._accumulated_score = max(
            0.0, _safe_float(snapshot.get("accumulated_score"), 0.0)
        )
        self._consecutive_second_person_frames = max(
            0, _safe_int(snapshot.get("consecutive_second_person_frames"), 0)
        )
        self._second_person_event_ids = _parse_uuids(
            snapshot.get("second_person_event_ids", [])
        )
        self._second_person_fired = _safe_bool(
            snapshot.get("second_person_fired"), False
        )

        raw_off_start = snapshot.get("gaze_off_start_ms")
        if raw_off_start is None or isinstance(raw_off_start, bool):
            self._gaze_off_start_ms = None
        else:
            parsed_off = _safe_int(raw_off_start, -1)
            self._gaze_off_start_ms = parsed_off if parsed_off >= 0 else None
        self._gaze_off_event_ids = _parse_uuids(
            snapshot.get("gaze_off_event_ids", [])
        )

        gaze_events_list: list[GazeAwayEvent] = []
        raw_gaze_events = snapshot.get("gaze_away_events", [])
        if isinstance(raw_gaze_events, list):
            for entry in raw_gaze_events:
                if not isinstance(entry, dict):
                    continue
                if "started_at_ms" not in entry or "ended_at_ms" not in entry:
                    continue
                if isinstance(entry["started_at_ms"], bool) or isinstance(
                    entry["ended_at_ms"], bool
                ):
                    continue
                started = _safe_int(entry["started_at_ms"], -1)
                ended = _safe_int(entry["ended_at_ms"], -1)
                if started < 0 or ended < 0:
                    logger.warning(
                        "Skipping malformed gaze_away_event entry in snapshot: %r",
                        entry,
                    )
                    continue
                gaze_events_list.append(
                    GazeAwayEvent(
                        started_at_ms=started,
                        ended_at_ms=ended,
                        contributing_event_ids=tuple(
                            _parse_uuids(
                                entry.get("contributing_event_ids", [])
                            )
                        ),
                    )
                )
        gaze_events_list.sort(key=lambda ev: (ev.ended_at_ms, ev.started_at_ms))
        self._gaze_away_events = collections.deque(gaze_events_list)
        self._gaze_termination_fired = _safe_bool(
            snapshot.get("gaze_termination_fired"), False
        )

        self._liveness_spoof_run_length = max(
            0, _safe_int(snapshot.get("liveness_spoof_run_length"), 0)
        )
        liveness_pairs: list[tuple[LivenessResult, uuid.UUID]] = []
        raw_liveness = snapshot.get("liveness_window", [])
        if isinstance(raw_liveness, list):
            for entry in raw_liveness:
                if not isinstance(entry, dict):
                    continue
                if "event_id" not in entry or not isinstance(
                    entry.get("is_real"), bool
                ):
                    logger.warning(
                        "Skipping malformed liveness_window entry in snapshot: %r",
                        entry,
                    )
                    continue
                try:
                    eid = uuid.UUID(str(entry["event_id"]))
                except (ValueError, TypeError):
                    logger.warning(
                        "Skipping malformed liveness_window event_id in snapshot: %r",
                        entry,
                    )
                    continue
                is_real = entry["is_real"]
                interval = _parse_interval(
                    entry, default=1.0 if is_real else 0.0
                )
                liveness_pairs.append(
                    (
                        LivenessResult(
                            modality="face",
                            event_type="real" if is_real else "spoof",
                            confidence=interval,
                            is_real=is_real,
                        ),
                        eid,
                    )
                )
        liv_limit = max(0, int(self._policy.liveness_confirmation_frames))
        if liv_limit and len(liveness_pairs) > liv_limit:
            liveness_pairs = liveness_pairs[-liv_limit:]
        self._liveness_window = collections.deque(p[0] for p in liveness_pairs)
        self._liveness_event_ids_window = collections.deque(
            p[1] for p in liveness_pairs
        )

        self._identity_mismatch_fired = _safe_bool(
            snapshot.get("identity_mismatch_fired"), False
        )
        self._identity_unavailable_fired = _safe_bool(
            snapshot.get("identity_unavailable_fired"), False
        )
        identity_pairs: list[tuple[IdentityMatchResult, uuid.UUID]] = []
        raw_identity = snapshot.get("identity_window", [])
        if isinstance(raw_identity, list):
            for entry in raw_identity:
                if not isinstance(entry, dict):
                    continue
                if "event_id" not in entry or "similarity" not in entry:
                    continue
                if isinstance(entry["similarity"], bool):
                    continue
                try:
                    eid = uuid.UUID(str(entry["event_id"]))
                except (ValueError, TypeError):
                    logger.warning(
                        "Skipping malformed identity_window event_id in snapshot: %r",
                        entry,
                    )
                    continue
                raw_sim = entry["similarity"]
                try:
                    sim_val = float(raw_sim)
                except (ValueError, TypeError):
                    continue
                if not math.isfinite(sim_val):
                    continue
                similarity = max(0.0, min(1.0, sim_val))
                interval = _parse_interval(entry, default=similarity)
                identity_pairs.append(
                    (
                        IdentityMatchResult(
                            modality="identity",
                            event_type="match"
                            if similarity >= self._policy.identity_similarity_threshold
                            else "mismatch",
                            confidence=interval,
                            similarity=similarity,
                        ),
                        eid,
                    )
                )
        id_limit = max(0, int(self._policy.identity_confirmation_frames))
        if id_limit and len(identity_pairs) > id_limit:
            identity_pairs = identity_pairs[-id_limit:]
        self._identity_window = collections.deque(p[0] for p in identity_pairs)
        self._identity_event_ids_window = collections.deque(
            p[1] for p in identity_pairs
        )

        raw_reinstate_id = snapshot.get("last_reinstate_id")
        self._last_reinstate_id = (
            raw_reinstate_id
            if isinstance(raw_reinstate_id, str) and raw_reinstate_id
            else None
        )

    # -----------------------------------------------------------------
    # Path 1: zero-tolerance (second person)
    # -----------------------------------------------------------------

    def process_face_presence(
        self,
        result: FacePresenceResult,
        *,
        telemetry_event_id: uuid.UUID,
    ) -> list[FlagDecision]:
        """Process a face-presence inference result.

        When the face count is ≥ 2 for
        ``PolicyConfig.second_face_confirmation_frames`` consecutive
        frames, emits a ``CRITICAL`` flag with
        ``triggered_termination=True``.

        The 2–3-frame confirmation window is **noise filtering**, not
        leniency (per ``SKILLS_ALIGNMENT.md`` §6).
        """

        if self._second_person_fired:
            return []

        if not self._policy.terminate_on_second_face:
            return []

        if result.face_count >= 2:
            self._consecutive_second_person_frames += 1
            self._second_person_event_ids.append(telemetry_event_id)

            if (
                self._consecutive_second_person_frames
                >= self._policy.second_face_confirmation_frames
            ):
                self._second_person_fired = True
                decision = FlagDecision(
                    rule_code=RULE_SECOND_PERSON,
                    severity=_CRITICAL,
                    confidence=result.confidence,
                    triggered_termination=True,
                    detail={
                        "face_count": result.face_count,
                        "confirmation_frames": (
                            self._policy.second_face_confirmation_frames
                        ),
                    },
                    contributing_event_ids=tuple(
                        self._second_person_event_ids
                    ),
                )
                return [decision]
        else:
            # Reset: the streak was broken.
            self._consecutive_second_person_frames = 0
            self._second_person_event_ids.clear()

        return []

    # -----------------------------------------------------------------
    # Path 4: liveness / anti-spoofing
    # -----------------------------------------------------------------

    def process_liveness(
        self,
        result: LivenessResult,
        *,
        telemetry_event_id: uuid.UUID,
    ) -> list[FlagDecision]:
        """Process a liveness inference result.

        The liveness modality catches print and screen-replay spoofing
        specifically — not deepfakes or 3D masks (``docs/04-inference-modules-design.md``
        §7).  A failed check is one where ``is_real=False``: the
        model returned ``is_real=False`` or its raw confidence was
        below the policy threshold.

        Aggregates frames into a rolling window of length
        ``PolicyConfig.liveness_confirmation_frames``. If **all** frames
        in the window are ``is_real=False``, a flag is raised. The
        confidence interval is computed across the window (mean, min, max
        of the raw confidence scores).

        Branches on ``PolicyConfig.liveness_check_action``:

        - ``CRITICAL_TERMINATE``: emit a ``CRITICAL`` flag with
          ``triggered_termination=True``.
        - ``MEDIUM_ACCUMULATE``: emit a ``MEDIUM`` flag with
          ``score_delta=1.0`` that contributes to the
          accumulated-score path.

        Returns ``[]`` if liveness check is disabled on the policy,
        if the window is not yet full of spoof frames, or if the
        flag has already fired for this session.
        """

        if not self._policy.liveness_check_enabled:
            return []

        window_size = self._policy.liveness_confirmation_frames

        # Maintain the rolling window for every result. A real frame
        # inside the window breaks the spoof streak (the all-spoof
        # condition in the window check below fails) and resets the
        # per-streak fire counter.
        self._liveness_window.append(result)
        self._liveness_event_ids_window.append(telemetry_event_id)
        if len(self._liveness_window) > window_size:
            self._liveness_window.popleft()
            self._liveness_event_ids_window.popleft()

        if result.is_real:
            self._liveness_spoof_run_length = 0
            return []

        # Count consecutive spoof frames since the last real frame.
        # We fire once every `window_size` spoof frames — each fire
        # represents a fully-confirmed window pattern.
        self._liveness_spoof_run_length += 1

        if len(self._liveness_window) < window_size:
            return []

        # The flag condition: every frame in the window must be a spoof
        if any(r.is_real for r in self._liveness_window):
            return []

        # Fire only when the current run length is a multiple of
        # `window_size`, so a sustained spoof streak produces one fire
        # every `window_size` frames rather than one per frame.
        if self._liveness_spoof_run_length % window_size != 0:
            return []

        # We have a confirmed spoof window. Compute the interval.
        scores = [r.confidence.score for r in self._liveness_window]
        mean_score = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)

        # Clamp the mean inside [min, max] to defend against floating-point
        # drift when all scores are equal (e.g. sum of 3 * 0.8 / 3 = 0.800...2).
        clamped_mean = max(min_score, min(max_score, mean_score))

        interval = ConfidenceInterval(
            lower=min_score, score=clamped_mean, upper=max_score
        )

        if self._policy.liveness_check_action == LivenessAction.CRITICAL_TERMINATE:
            return [
                FlagDecision(
                    rule_code=RULE_LIVENESS_CHECK_FAILED,
                    severity=_CRITICAL,
                    confidence=interval,
                    triggered_termination=True,
                    detail={
                        "window_size": window_size,
                        "mean_confidence": clamped_mean,
                        "min_confidence": min_score,
                        "max_confidence": max_score,
                        "threshold": self._policy.liveness_score_threshold,
                        "liveness_check_action": (
                            LivenessAction.CRITICAL_TERMINATE.value
                        ),
                    },
                    contributing_event_ids=tuple(self._liveness_event_ids_window),
                )
            ]

        # MEDIUM_ACCUMULATE: contributes to the accumulated score.
        weight = self._policy.weight_for(RULE_LIVENESS_CHECK_FAILED)
        decision = FlagDecision(
            rule_code=RULE_LIVENESS_CHECK_FAILED,
            severity=_MEDIUM,
            confidence=interval,
            triggered_termination=False,
            detail={
                "window_size": window_size,
                "mean_confidence": clamped_mean,
                "min_confidence": min_score,
                "max_confidence": max_score,
                "threshold": self._policy.liveness_score_threshold,
                "liveness_check_action": (
                    LivenessAction.MEDIUM_ACCUMULATE.value
                ),
            },
            contributing_event_ids=tuple(self._liveness_event_ids_window),
            score_delta=weight,
        )

        self._accumulated_score += weight

        decisions = [decision]
        acc_decision = self._check_accumulated_threshold(
            contributing_event_ids=tuple(self._liveness_event_ids_window),
        )
        if acc_decision is not None:
            decisions.append(acc_decision)
        return decisions

    # -----------------------------------------------------------------
    # Path 2: gaze-away frequency ladder
    # -----------------------------------------------------------------

    def process_gaze(
        self,
        result: HeadPoseGazeResult,
        *,
        telemetry_event_id: uuid.UUID,
        frame_timestamp_ms: int,
    ) -> list[FlagDecision]:
        """Process a head-pose/gaze inference result.

        Stage 2 of the gaze pipeline: merge consecutive
        ``off_screen`` frames into ``GazeAwayEvent`` objects once they
        exceed ``gaze_min_duration_ms``.  Then evaluate the
        rolling-window count against the warning and termination
        limits.

        ``frame_timestamp_ms`` MUST be a UTC wall-clock epoch timestamp
        in milliseconds (not ``time.monotonic()``) so rolling windows
        remain consistent across reconnects to different pods.

        Returns zero, one, or two ``FlagDecision`` objects:
        - A ``MEDIUM`` flag at the warning limit.
        - A ``CRITICAL`` flag (with termination) at the termination
          limit.
        - The accumulated-score ``CRITICAL`` flag if Path 3 trips.
        """

        if self._gaze_termination_fired:
            return []

        decisions: list[FlagDecision] = []

        if result.off_screen is None:
            # no_landmarks frame. Excluded from the gaze accumulator entirely
            # so it doesn't double-count with the face-presence module's
            # EVENT_NO_FACE signal.  The streak is neither continued nor
            # broken; this frame simply doesn't exist to the gaze module.
            pass
        elif result.off_screen:
            # Continue / start an off-screen streak
            if self._gaze_off_start_ms is None:
                self._gaze_off_start_ms = frame_timestamp_ms
            self._gaze_off_event_ids.append(telemetry_event_id)
        else:
            # On-screen: close any active streak if it exceeded the
            # minimum duration
            if self._gaze_off_start_ms is not None:
                duration_ms = frame_timestamp_ms - self._gaze_off_start_ms
                if duration_ms >= self._policy.gaze_min_duration_ms:
                    event = GazeAwayEvent(
                        started_at_ms=self._gaze_off_start_ms,
                        ended_at_ms=frame_timestamp_ms,
                        contributing_event_ids=tuple(
                            self._gaze_off_event_ids
                        ),
                    )
                    self._gaze_away_events.append(event)

                # Reset streak regardless of whether it qualified
                self._gaze_off_start_ms = None
                self._gaze_off_event_ids = []

        # Expire old events outside the rolling window
        window_start_ms = (
            frame_timestamp_ms - self._policy.gaze_window_seconds * 1000
        )
        while (
            self._gaze_away_events
            and self._gaze_away_events[0].ended_at_ms < window_start_ms
        ):
            self._gaze_away_events.popleft()

        count = len(self._gaze_away_events)

        # Evaluate thresholds (termination takes priority over warning)
        if count >= self._policy.gaze_termination_limit:
            self._gaze_termination_fired = True
            # Gather all contributing event IDs from events in window
            all_ids: list[uuid.UUID] = []
            for ev in self._gaze_away_events:
                all_ids.extend(ev.contributing_event_ids)
            decisions.append(
                FlagDecision(
                    rule_code=RULE_GAZE_AWAY_FREQUENCY,
                    severity=_CRITICAL,
                    confidence=result.confidence,
                    triggered_termination=True,
                    detail={
                        "gaze_away_count": count,
                        "gaze_termination_limit": (
                            self._policy.gaze_termination_limit
                        ),
                        "window_seconds": self._policy.gaze_window_seconds,
                    },
                    contributing_event_ids=tuple(all_ids),
                )
            )
        elif count >= self._policy.gaze_warning_limit:
            # Collect contributing IDs from the most recent event only
            # (the one that tipped us over the warning threshold)
            latest = self._gaze_away_events[-1] if self._gaze_away_events else None
            contributing = (
                latest.contributing_event_ids if latest else ()
            )
            weight = self._policy.weight_for(RULE_GAZE_AWAY_FREQUENCY)

            medium_decision = FlagDecision(
                rule_code=RULE_GAZE_AWAY_FREQUENCY,
                severity=_MEDIUM,
                confidence=result.confidence,
                triggered_termination=False,
                detail={
                    "gaze_away_count": count,
                    "gaze_warning_limit": self._policy.gaze_warning_limit,
                    "window_seconds": self._policy.gaze_window_seconds,
                },
                contributing_event_ids=contributing,
                score_delta=weight,
            )
            decisions.append(medium_decision)

            # Apply the score delta to the running accumulator
            self._accumulated_score += weight
            acc_decision = self._check_accumulated_threshold(
                contributing_event_ids=contributing,
            )
            if acc_decision is not None:
                decisions.append(acc_decision)

        return decisions

    # -----------------------------------------------------------------
    # Path 5: identity match
    # -----------------------------------------------------------------

    def process_identity_match(
        self,
        result: IdentityMatchResult,
        *,
        telemetry_event_id: uuid.UUID,
    ) -> list[FlagDecision]:
        """Process an identity-match inference result.

        Aggregates frames into a rolling window of length
        ``PolicyConfig.identity_confirmation_frames``. If **all** frames
        in the window fail the similarity threshold
        (``similarity < PolicyConfig.identity_similarity_threshold``),
        a flag is raised.  The confidence interval is computed across
        the window (mean, min, max of the raw similarity scores).

        A failed check always results in a ``CRITICAL`` flag with
        ``triggered_termination=True`` (zero-tolerance rule, similar
        to second_person detection).

        Returns ``[]`` if the window is not yet full of mismatch
        frames, or if the flag has already fired for this session.
        """

        if self._identity_mismatch_fired:
            return []

        window_size = self._policy.identity_confirmation_frames
        threshold = self._policy.identity_similarity_threshold

        # Maintain the rolling window. A matching frame breaks the
        # mismatch streak; we don't clear the window, but the all-fail
        # condition below will catch it.
        self._identity_window.append(result)
        self._identity_event_ids_window.append(telemetry_event_id)
        if len(self._identity_window) > window_size:
            self._identity_window.popleft()
            self._identity_event_ids_window.popleft()

        if len(self._identity_window) < window_size:
            return []

        # The flag condition: every frame in the window must be a mismatch
        if any(r.similarity >= threshold for r in self._identity_window):
            return []

        # We have a confirmed mismatch window. Compute the interval.
        scores = [r.similarity for r in self._identity_window]
        mean_score = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)

        clamped_mean = max(min_score, min(max_score, mean_score))

        interval = ConfidenceInterval(
            lower=min_score, score=clamped_mean, upper=max_score
        )

        self._identity_mismatch_fired = True

        return [
            FlagDecision(
                rule_code=RULE_IDENTITY_MISMATCH,
                severity=_CRITICAL,
                confidence=interval,
                triggered_termination=True,
                detail={
                    "window_size": window_size,
                    "mean_similarity": clamped_mean,
                    "min_similarity": min_score,
                    "max_similarity": max_score,
                    "threshold": threshold,
                },
                contributing_event_ids=tuple(self._identity_event_ids_window),
            )
        ]

    def process_identity_check_unavailable(
        self,
        *,
        telemetry_event_id: uuid.UUID | None = None,
    ) -> list[FlagDecision]:
        """Emit a mandatory-review flag for identity-check unavailability.

        Called when the identity backend could not be constructed at
        WebSocket handshake time (e.g., ``face_recognition`` library
        not installed) but a valid ``IdentityVerificationOverrideRequest``
        exists. The session proceeds with ``identity_verification_status
        = unavailable`` but a proctor must review the session.

        This is a synthetic event — no inference result to aggregate.
        Emits a single ``MEDIUM`` severity flag once per session (guarded
        by ``self._identity_unavailable_fired`` so reconnects do not
        emit duplicate mandatory-review flags).
        """
        if self._identity_unavailable_fired:
            return []
        self._identity_unavailable_fired = True
        contributing = (
            (telemetry_event_id,) if telemetry_event_id is not None else ()
        )
        return [
            FlagDecision(
                rule_code=RULE_IDENTITY_CHECK_UNAVAILABLE,
                severity=_MEDIUM,
                confidence=ConfidenceInterval(lower=1.0, score=1.0, upper=1.0),
                triggered_termination=False,
                detail={
                    "reason": (
                        "identity backend unavailable at session start; "
                        "override exists, mandatory review required"
                    ),
                },
                contributing_event_ids=contributing,
            )
        ]

    def process_object_detection(
        self,
        result: ObjectDetectionResult,
        *,
        telemetry_event_id: uuid.UUID,
        now: Any,
    ) -> list[FlagDecision]:
        """Process an object-detection inference result.

        Parameters
        ----------
        result:
            A single denylist detection (book, cell phone, etc.).
        telemetry_event_id:
            The ``TelemetryEvent.id`` for this detection.
        now:
            Current UTC ``datetime``, used for exemption window check.

        Returns
        -------
        list[FlagDecision]
            Zero or one flag decisions.

        Book handling:
            Book detections always reach this method.  Whether they
            escalate to a flag depends on
            ``ExamSession.allowed_reference_materials``.

        Exemption handling:
            Before finalising the flag, check ``AccommodationExemption``
            for a matching ``participant_id`` + ``object_class``.
            Matching → downgrade severity to ``LOW``, set
            ``suppressed_by_exemption_id``.
        """

        detected_class = result.detected_class

        # Book-detection severity check
        if detected_class == "book":
            if not should_flag_book(
                self._ctx.allowed_reference_materials,
                self._ctx.permitted_material_details,
            ):
                return []

        # Check exemptions
        exemption = find_matching_exemption(
            participant_id=self._ctx.participant_id,
            object_class=detected_class,
            exam_reference=self._ctx.exam_reference,
            now=now,
            exemptions=self._ctx.exemptions,
        )

        if detected_class == "book":
            rule_code = BOOK_RULE_CODE
        else:
            rule_code = RULE_OBJECT_DETECTED

        base_severity = (
            BOOK_FLAG_SEVERITY if detected_class == "book" else _MEDIUM
        )

        if exemption is not None:
            severity = SUPPRESSED_SEVERITY
            suppressed_by = exemption.id
        else:
            severity = base_severity
            suppressed_by = None

        decision = FlagDecision(
            rule_code=rule_code,
            severity=severity,
            confidence=result.confidence,
            triggered_termination=False,
            suppressed_by_exemption_id=suppressed_by,
            detail={
                "detected_class": detected_class,
                "yolo_confidence": result.confidence.score,
                "suppressed": exemption is not None,
            },
            contributing_event_ids=(telemetry_event_id,),
        )

        # Non-suppressed MEDIUM detections contribute to accumulation
        if severity == _MEDIUM:
            weight = self._policy.weight_for(rule_code)
            decision = FlagDecision(
                rule_code=decision.rule_code,
                severity=decision.severity,
                confidence=decision.confidence,
                triggered_termination=decision.triggered_termination,
                suppressed_by_exemption_id=decision.suppressed_by_exemption_id,
                detail=decision.detail,
                contributing_event_ids=decision.contributing_event_ids,
                score_delta=weight,
            )
            self._accumulated_score += weight

            decisions = [decision]
            acc_decision = self._check_accumulated_threshold(
                contributing_event_ids=(telemetry_event_id,),
            )
            if acc_decision is not None:
                decisions.append(acc_decision)
            return decisions

        return [decision]

    # -----------------------------------------------------------------
    # Browser events
    # -----------------------------------------------------------------

    def process_browser_event(
        self,
        result: BrowserEventResult,
        *,
        telemetry_event_id: uuid.UUID,
    ) -> list[FlagDecision]:
        """Process a browser-event inference result.

        ``visibilitychange`` and ``blur`` events contribute to the
        accumulated-score path as ``MEDIUM`` flags.  Diagnostic lifecycle
        events (e.g. ``audio_status``) return no flags.  Other browser
        events are logged as ``MEDIUM`` flags without accumulation.
        """
        if result.event_type in _NON_FLAGGING_BROWSER_EVENTS:
            return []

        accumulates = result.event_type in _BROWSER_ACCUMULATION_EVENTS
        weight = self._policy.weight_for(RULE_BROWSER_EVENT) if accumulates else 0.0

        decision = FlagDecision(
            rule_code=RULE_BROWSER_EVENT,
            severity=_MEDIUM,
            confidence=result.confidence,
            triggered_termination=False,
            detail={
                "browser_event_type": result.event_type,
                "detail": result.detail,
            },
            contributing_event_ids=(telemetry_event_id,),
            score_delta=weight,
        )

        decisions: list[FlagDecision] = [decision]

        if accumulates:
            self._accumulated_score += weight
            acc_decision = self._check_accumulated_threshold(
                contributing_event_ids=(telemetry_event_id,),
            )
            if acc_decision is not None:
                decisions.append(acc_decision)

        return decisions

    # -----------------------------------------------------------------
    # Path 6: Audio VAD
    # -----------------------------------------------------------------

    def process_audio_vad(
        self,
        result: AudioVadResult,
        *,
        telemetry_event_id: uuid.UUID,
    ) -> list[FlagDecision]:
        """Process an audio-vad inference result.

        Audio anomalies (``speech_detected`` or ``elevated_rms``)
        contribute to the accumulated-score path as ``MEDIUM`` flags.
        The inference runner has already performed the aggregation within
        the chunk (computing speech_ratio across frames, checking against
        ``PolicyConfig.audio_speech_ratio_threshold``, dropping
        intermittent frames).  This aggregator method evaluates the chunk
        level result.

        Returns ``[]`` if the chunk is silence.
        """

        # Using result.event_type == "silence" per AudioVadRunner.run.
        if result.event_type == "silence":
            return []

        weight = self._policy.weight_for(RULE_AUDIO_ANOMALY)

        decision = FlagDecision(
            rule_code=RULE_AUDIO_ANOMALY,
            severity=_MEDIUM,
            confidence=result.confidence,
            triggered_termination=False,
            detail={
                "audio_event_type": result.event_type,
                "speech_ratio": result.speech_ratio,
                "rms_db": result.rms_db,
                "speech_ratio_threshold": self._policy.audio_speech_ratio_threshold,
                "noise_floor_dbfs": self._policy.audio_noise_floor_dbfs,
            },
            contributing_event_ids=(telemetry_event_id,),
            score_delta=weight,
        )

        self._accumulated_score += weight

        decisions: list[FlagDecision] = [decision]
        acc_decision = self._check_accumulated_threshold(
            contributing_event_ids=(telemetry_event_id,),
        )
        if acc_decision is not None:
            decisions.append(acc_decision)
        return decisions

    # -----------------------------------------------------------------
    # Path 7: accumulated-score threshold check
    # -----------------------------------------------------------------

    def _check_accumulated_threshold(
        self,
        *,
        contributing_event_ids: tuple[uuid.UUID, ...],
    ) -> FlagDecision | None:
        """Check whether the accumulated score has crossed the threshold.

        Branches on ``PolicyConfig.medium_score_action``:

        - ``AUTO_TERMINATE`` (legacy default): emits a ``CRITICAL`` flag
          with ``triggered_termination=True``.  Fires through the
          existing kill-switch mechanism — no new "pending termination"
          hold state.  Per the design doc §Path 3, this is overridable
          via the live-proctor fast-track-undo path
          (``TERMINATED → REINSTATED`` state-machine transition,
          triggered by an ``OVERTURNED`` ``ProctorReview`` against
          the triggering flag).
        - ``FLAG_FOR_REVIEW``: emits a ``CRITICAL`` flag with
          ``triggered_termination=False``.  The session stays live;
          a human reviewer must act.  Auto-termination is deferred
          to the reviewer's decision.

        Returns ``None`` if the threshold is not crossed, or if the
        path is disabled (``medium_score_termination_threshold = 0``).
        """

        threshold = self._policy.medium_score_termination_threshold
        if threshold <= 0:
            # Threshold of 0 means the accumulated-score path is
            # disabled (PolicyConfig.medium_score_termination_threshold
            # has a >= 0 constraint, so 0 is the only way to disable).
            return None

        if self._accumulated_score < threshold:
            return None

        if self._policy.medium_score_action == MediumScoreAction.AUTO_TERMINATE:
            return FlagDecision(
                rule_code=RULE_ACCUMULATED_SCORE,
                severity=_CRITICAL,
                confidence=ConfidenceInterval(
                    lower=1.0, score=1.0, upper=1.0,
                ),
                triggered_termination=True,
                detail={
                    "accumulated_score": self._accumulated_score,
                    "threshold": threshold,
                    "medium_score_action": MediumScoreAction.AUTO_TERMINATE.value,
                },
                contributing_event_ids=contributing_event_ids,
            )

        # FLAG_FOR_REVIEW: CRITICAL flag, no auto-termination.
        return FlagDecision(
            rule_code=RULE_ACCUMULATED_SCORE,
            severity=_CRITICAL,
            confidence=ConfidenceInterval(
                lower=1.0, score=1.0, upper=1.0,
            ),
            triggered_termination=False,
            detail={
                "accumulated_score": self._accumulated_score,
                "threshold": threshold,
                "medium_score_action": MediumScoreAction.FLAG_FOR_REVIEW.value,
            },
            contributing_event_ids=contributing_event_ids,
        )
