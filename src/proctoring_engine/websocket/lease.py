"""Single-active-connection lease store for WebSocket sessions.

Prevents a student from opening two simultaneous WebSocket connections
(e.g., two browser tabs or two devices) for the same ``session_id``.

Two implementations satisfy :class:`ConnectionLeaseStore`:

* :class:`InMemoryConnectionLeaseStore` — process-local, thread-safe,
  monotonic-clock TTL. Suitable for single-replica dev/test setups.
* :class:`RedisConnectionLeaseStore` — shared across Kubernetes replicas
  using Redis ``SET ... NX EX`` and atomic Lua compare-and-expire /
  compare-and-delete scripts so a dying old socket can never renew or
  release a newly reconnected socket's lease.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable


DEFAULT_LEASE_KEY_PREFIX = "ws_lease"
# Strictly above heartbeat_timeout_seconds (15s) + heartbeat_interval_seconds (5s)
# so a healthy connection or a slightly delayed pong never loses its lease
# before _heartbeat_loop has a chance to close it.
DEFAULT_LEASE_TTL_SECONDS = 25

# Atomically extend TTL only if the caller still owns the lease.
# KEYS[1] = lease key, ARGV[1] = expected conn_id, ARGV[2] = ttl_seconds
_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('EXPIRE', KEYS[1], ARGV[2])
end
return 0
"""

# Atomically delete only if the caller still owns the lease.
# KEYS[1] = lease key, ARGV[1] = expected conn_id
_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


@runtime_checkable
class ConnectionLeaseStore(Protocol):
    """Contract for acquiring, renewing, and releasing a session WS lease."""

    async def acquire(self, session_id: str, conn_id: str) -> bool:
        """Atomically claim ``session_id`` for ``conn_id`` if unheld/expired."""

    async def renew(self, session_id: str, conn_id: str) -> bool:
        """Extend the lease TTL if ``conn_id`` still owns ``session_id``."""

    async def release(self, session_id: str, conn_id: str) -> bool:
        """Release the lease if ``conn_id`` still owns ``session_id``."""


@dataclass(slots=True)
class _LeaseEntry:
    conn_id: str
    expires_at: float


class InMemoryConnectionLeaseStore:
    """Thread-safe, process-local :class:`ConnectionLeaseStore`.

    Uses a monotonic clock so wall-clock jumps cannot extend or expire a
    live lease. Tests may inject ``clock=`` for deterministic expiry checks.
    """

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: dict[str, _LeaseEntry] = {}
        self._lock = threading.Lock()

    async def acquire(self, session_id: str, conn_id: str) -> bool:
        if not session_id or not conn_id:
            raise ValueError("session_id and conn_id must be non-empty strings")
        now = self._clock()
        with self._lock:
            existing = self._entries.get(session_id)
            if existing is not None and existing.expires_at > now:
                return False
            self._entries[session_id] = _LeaseEntry(
                conn_id=conn_id,
                expires_at=now + self._ttl,
            )
            return True

    async def renew(self, session_id: str, conn_id: str) -> bool:
        if not session_id or not conn_id:
            return False
        now = self._clock()
        with self._lock:
            existing = self._entries.get(session_id)
            if existing is None or existing.expires_at <= now:
                self._entries.pop(session_id, None)
                return False
            if not secrets.compare_digest(existing.conn_id, conn_id):
                return False
            existing.expires_at = now + self._ttl
            return True

    async def release(self, session_id: str, conn_id: str) -> bool:
        if not session_id or not conn_id:
            return False
        with self._lock:
            existing = self._entries.get(session_id)
            if existing is None:
                return False
            if not secrets.compare_digest(existing.conn_id, conn_id):
                return False
            del self._entries[session_id]
            return True


class RedisConnectionLeaseStore:
    """Redis-backed :class:`ConnectionLeaseStore` with atomic Lua guards.

    Stores ``ws_lease:{session_id} -> conn_id`` with TTL ``ttl_seconds``.
    """

    def __init__(
        self,
        client: object,
        ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        *,
        key_prefix: str = DEFAULT_LEASE_KEY_PREFIX,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if not key_prefix:
            raise ValueError("key_prefix must be a non-empty string")
        self._client = client
        self._ttl = ttl_seconds
        self._key_prefix = key_prefix
        self._renew_script = client.register_script(_RENEW_LUA)  # type: ignore[attr-defined]
        self._release_script = client.register_script(_RELEASE_LUA)  # type: ignore[attr-defined]

    def _key(self, session_id: str) -> str:
        return f"{self._key_prefix}:{session_id}"

    async def acquire(self, session_id: str, conn_id: str) -> bool:
        if not session_id or not conn_id:
            raise ValueError("session_id and conn_id must be non-empty strings")
        result = await self._client.set(  # type: ignore[attr-defined]
            self._key(session_id),
            conn_id,
            nx=True,
            ex=self._ttl,
        )
        return bool(result)

    async def renew(self, session_id: str, conn_id: str) -> bool:
        if not session_id or not conn_id:
            return False
        result = await self._renew_script(  # type: ignore[misc]
            keys=[self._key(session_id)],
            args=[conn_id, str(self._ttl)],
        )
        return bool(result)

    async def release(self, session_id: str, conn_id: str) -> bool:
        if not session_id or not conn_id:
            return False
        result = await self._release_script(  # type: ignore[misc]
            keys=[self._key(session_id)],
            args=[conn_id],
        )
        return bool(result)


__all__ = [
    "ConnectionLeaseStore",
    "DEFAULT_LEASE_KEY_PREFIX",
    "DEFAULT_LEASE_TTL_SECONDS",
    "InMemoryConnectionLeaseStore",
    "RedisConnectionLeaseStore",
]
