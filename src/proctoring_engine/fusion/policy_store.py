"""Live DB/Redis lookup and caching for ``PolicyConfig`` snapshots,
participant ``AccommodationExemption`` records, and ``EnrollmentReference``
embeddings at WebSocket handshake time.

Design guardrails:
1. Honors ``USE_HARDCODED_POLICY`` strictly: when ``true``, returns
   ``PolicySnapshot.default_hardcoded()`` without touching Postgres/Redis.
   When ``false``, loads the session's bound ``PolicyConfig`` row from cache
   (key ``policy_config:{policy_config_id}``) or Postgres.
2. Caches snapshots in Redis with a short TTL
   (``DEFAULT_POLICY_CACHE_TTL_SECONDS = 300``) so exam-start spikes don't
   hammer Postgres.  ``POST /admin/policy-config`` invalidates both the new
   and superseded policy IDs (plus name key) right after commit.
3. Callers bind the returned ``PolicySnapshot``, ``exemptions``, and
   ``enrollment_embedding`` into the frozen ``SessionContext`` **once** at
   ``/ws`` handshake, preserving mid-exam immutability.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.orm import Session

from proctoring_engine.config import get_settings
from proctoring_engine.fusion.aggregator import PolicySnapshot
from proctoring_engine.fusion.exemptions import ExemptionRecord
from proctoring_engine.models import (
    AccommodationExemption,
    EnrollmentReference,
    PolicyConfig,
)


logger = logging.getLogger(__name__)

DEFAULT_POLICY_CACHE_KEY_PREFIX = "policy_config"
DEFAULT_POLICY_CACHE_TTL_SECONDS = 300  # 5 minutes


def policy_cache_key_for_id(
    policy_config_id: uuid.UUID | str,
    *,
    prefix: str = DEFAULT_POLICY_CACHE_KEY_PREFIX,
) -> str:
    """Cache key for a specific versioned ``PolicyConfig`` snapshot ID."""
    return f"{prefix}:{policy_config_id}"


def policy_cache_key_for_name(
    name: str,
    *,
    prefix: str = DEFAULT_POLICY_CACHE_KEY_PREFIX,
) -> str:
    """Cache key for an active ``PolicyConfig`` lookup by policy/exam name."""
    return f"{prefix}:name:{name}"


@runtime_checkable
class PolicyConfigCache(Protocol):
    """Synchronous cache contract for serialized :class:`PolicySnapshot`s."""

    def get(self, key: str) -> PolicySnapshot | None:
        """Return the cached snapshot for ``key``, or ``None``."""

    def set(self, key: str, snapshot: PolicySnapshot) -> None:
        """Store ``snapshot`` at ``key`` with the configured TTL."""

    def invalidate(self, key: str) -> None:
        """Delete ``key`` from the cache if present."""


class InMemoryPolicyConfigCache:
    """Thread-safe, process-local :class:`PolicyConfigCache` for dev/tests."""

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_POLICY_CACHE_TTL_SECONDS,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl = int(ttl_seconds)
        self._clock = clock
        self._entries: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> PolicySnapshot | None:
        if not key:
            return None
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            raw, expires_at = entry
            if expires_at <= now:
                self._entries.pop(key, None)
                return None
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                return None
            return PolicySnapshot.from_dict(parsed)
        except (ValueError, TypeError, KeyError):
            logger.warning("Corrupt in-memory policy cache entry for %s.", key)
            return None

    def set(self, key: str, snapshot: PolicySnapshot) -> None:
        if not key:
            return
        raw = json.dumps(
            snapshot.to_dict(),
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        expires_at = self._clock() + self._ttl
        with self._lock:
            self._entries[key] = (raw, expires_at)

    def invalidate(self, key: str) -> None:
        if not key:
            return
        with self._lock:
            self._entries.pop(key, None)


class RedisPolicyConfigCache:
    """Redis-backed :class:`PolicyConfigCache` using a sync ``redis.Redis``."""

    def __init__(
        self,
        client: object,
        ttl_seconds: int = DEFAULT_POLICY_CACHE_TTL_SECONDS,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._client = client
        self._ttl = int(ttl_seconds)

    def get(self, key: str) -> PolicySnapshot | None:
        if not key:
            return None
        raw = self._client.get(key)  # type: ignore[attr-defined]
        if raw is None:
            return None
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                return None
            return PolicySnapshot.from_dict(parsed)
        except (UnicodeDecodeError, ValueError, TypeError, KeyError):
            logger.warning(
                "Corrupt Redis policy cache entry for %s; deleting and ignoring.",
                key,
            )
            try:
                self._client.delete(key)  # type: ignore[attr-defined]
            except Exception:
                pass
            return None

    def set(self, key: str, snapshot: PolicySnapshot) -> None:
        if not key:
            return
        raw = json.dumps(
            snapshot.to_dict(),
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        self._client.set(key, raw, ex=self._ttl)  # type: ignore[attr-defined]

    def invalidate(self, key: str) -> None:
        if not key:
            return
        self._client.delete(key)  # type: ignore[attr-defined]


def load_policy_snapshot_for_session(
    get_db: Callable[[], Session],
    policy_config_id: uuid.UUID,
    *,
    cache: PolicyConfigCache | None = None,
    use_hardcoded: bool | None = None,
) -> PolicySnapshot:
    """Resolve the immutable :class:`PolicySnapshot` for a WebSocket handshake.

    - When ``use_hardcoded`` (or ``get_settings().use_hardcoded_policy``) is
      ``True``, returns ``PolicySnapshot.default_hardcoded()`` immediately
      without touching Redis or Postgres.
    - Otherwise checks ``cache`` under ``policy_config:{policy_config_id}``
      first.  On cache miss, opens a short-lived DB session via ``get_db``,
      queries the bound ``PolicyConfig`` row, converts via
      :meth:`PolicySnapshot.from_orm`, warms the cache best-effort, and
      closes the DB session.
    - Raises :class:`LookupError` if the referenced ``PolicyConfig`` row does
      not exist (fail closed — never silently downgrades to hardcoded).
    """
    hardcoded = (
        get_settings().use_hardcoded_policy
        if use_hardcoded is None
        else use_hardcoded
    )
    if hardcoded:
        return PolicySnapshot.default_hardcoded()

    key = policy_cache_key_for_id(policy_config_id)
    if cache is not None:
        try:
            cached = cache.get(key)
            if cached is not None:
                return cached
        except Exception:
            logger.warning(
                "Policy cache read failed for %s; falling back to Postgres.",
                key,
                exc_info=True,
            )

    db = get_db()
    try:
        row = db.execute(
            select(PolicyConfig).where(PolicyConfig.id == policy_config_id)
        ).scalar_one_or_none()
        if row is None:
            raise LookupError(
                f"PolicyConfig {policy_config_id} not found for session."
            )
        snapshot = PolicySnapshot.from_orm(row)
    finally:
        db.close()

    if cache is not None:
        try:
            cache.set(key, snapshot)
        except Exception:
            logger.warning(
                "Policy cache write failed for %s; continuing with DB snapshot.",
                key,
                exc_info=True,
            )
    return snapshot


def invalidate_policy_cache_keys(
    cache: PolicyConfigCache | None,
    *,
    policy_ids: Iterable[uuid.UUID] = (),
    policy_names: Iterable[str] = (),
) -> None:
    """Best-effort invalidation after committing a new ``PolicyConfig``."""
    if cache is None:
        return
    keys = [policy_cache_key_for_id(pid) for pid in policy_ids]
    keys.extend(policy_cache_key_for_name(name) for name in policy_names if name)
    for key in keys:
        try:
            cache.invalidate(key)
        except Exception:
            logger.warning(
                "Policy cache invalidation failed for %s.",
                key,
                exc_info=True,
            )


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_exemptions_for_participant(
    db: Session,
    participant_id: uuid.UUID,
    *,
    exam_reference: str,
    now: datetime,
) -> frozenset[ExemptionRecord]:
    """Load active ``AccommodationExemption`` rows for one session handshake."""
    now_utc = _as_utc(now)
    rows = (
        db.execute(
            select(AccommodationExemption).where(
                AccommodationExemption.participant_id == participant_id,
                AccommodationExemption.exam_reference == exam_reference,
            )
        )
        .scalars()
        .all()
    )
    records: list[ExemptionRecord] = []
    for row in rows:
        eff = _as_utc(row.effective_at)
        exp = _as_utc(row.expires_at) if row.expires_at is not None else None
        if eff > now_utc:
            continue
        if exp is not None and now_utc >= exp:
            continue
        records.append(
            ExemptionRecord(
                id=row.id,
                participant_id=row.participant_id,
                object_class=row.object_class,
                exam_reference=row.exam_reference,
                effective_at=eff,
                expires_at=exp,
            )
        )
    return frozenset(records)


def load_enrollment_embedding(
    db: Session,
    participant_id: uuid.UUID,
) -> list[float] | None:
    """Return the latest non-revoked enrollment embedding vector, or ``None``."""
    row = (
        db.execute(
            select(EnrollmentReference)
            .where(
                EnrollmentReference.participant_id == participant_id,
                EnrollmentReference.revoked_at.is_(None),
            )
            .order_by(
                EnrollmentReference.enrolled_at.desc(),
                EnrollmentReference.id.desc(),
            )
            .limit(1)
        )
        .scalars()
        .first()
    )
    if row is None or not row.embedding:
        return None
    return [float(x) for x in row.embedding]


__all__ = [
    "DEFAULT_POLICY_CACHE_KEY_PREFIX",
    "DEFAULT_POLICY_CACHE_TTL_SECONDS",
    "InMemoryPolicyConfigCache",
    "PolicyConfigCache",
    "RedisPolicyConfigCache",
    "invalidate_policy_cache_keys",
    "load_enrollment_embedding",
    "load_exemptions_for_participant",
    "load_policy_snapshot_for_session",
    "policy_cache_key_for_id",
    "policy_cache_key_for_name",
]
