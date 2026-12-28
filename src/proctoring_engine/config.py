"""Environment-backed application settings with no import-time side effects."""

from __future__ import annotations

from dataclasses import dataclass
import math
from os import getenv

from dotenv import load_dotenv


_NON_DEV_ENVS: frozenset[str] = frozenset({"staging", "prod", "production"})


def is_non_dev_env(app_env: str) -> bool:
    """Return ``True`` when ``app_env`` denotes a staging or production tier."""
    return app_env.strip().lower() in _NON_DEV_ENVS


@dataclass(frozen=True, slots=True)
class Settings:
    """Configuration required by the service and schema tooling."""

    database_url: str
    app_env: str
    use_hardcoded_policy: bool = True
    run_embedded_workers: bool = True
    worker_health_host: str = "0.0.0.0"
    worker_health_port: int = 8081
    worker_drain_timeout_seconds: float = 25.0
    worker_heartbeat_stale_seconds: float = 30.0
    redis_url: str | None = None
    metrics_auth_token: str | None = None


def _parse_int(
    name: str,
    raw: str | None,
    *,
    default: int,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {raw!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {raw!r}")
    return value


def _parse_float(name: str, raw: str | None, *, default: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {raw!r}")
    return value


def _parse_bool(name: str, raw: str | None, *, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{name} must be a boolean ('true'/'false'), got {raw!r}"
    )


def assert_policy_config_safe(settings: Settings) -> None:
    """Fail fast at startup if hardcoded policy is active in staging/prod."""
    if is_non_dev_env(settings.app_env) and settings.use_hardcoded_policy:
        raise RuntimeError(
            f"USE_HARDCODED_POLICY=true is forbidden when "
            f"APP_ENV={settings.app_env!r}. Disable USE_HARDCODED_POLICY and "
            "wire DB/Redis policy lookup before deploying to staging or prod."
        )


def get_settings() -> Settings:
    """Load a local `.env` when present, then read current environment values."""

    load_dotenv(override=False)

    return Settings(
        database_url=getenv(
            "DATABASE_URL",
            "postgresql+psycopg://proctoring:change-me@localhost:5432/proctoring",
        ),
        app_env=getenv("APP_ENV", "development"),
        use_hardcoded_policy=_parse_bool(
            "USE_HARDCODED_POLICY",
            getenv("USE_HARDCODED_POLICY"),
            default=True,
        ),
        run_embedded_workers=_parse_bool(
            "RUN_EMBEDDED_WORKERS",
            getenv("RUN_EMBEDDED_WORKERS"),
            default=True,
        ),
        worker_health_host=(getenv("WORKER_HEALTH_HOST") or "").strip() or "0.0.0.0",
        worker_health_port=_parse_int(
            "WORKER_HEALTH_PORT",
            getenv("WORKER_HEALTH_PORT"),
            default=8081,
            min_value=0,
            max_value=65535,
        ),
        worker_drain_timeout_seconds=_parse_float(
            "WORKER_DRAIN_TIMEOUT_SECONDS",
            getenv("WORKER_DRAIN_TIMEOUT_SECONDS"),
            default=25.0,
        ),
        worker_heartbeat_stale_seconds=_parse_float(
            "WORKER_HEARTBEAT_STALE_SECONDS",
            getenv("WORKER_HEARTBEAT_STALE_SECONDS"),
            default=30.0,
        ),
        redis_url=(getenv("REDIS_URL") or "").strip() or None,
        metrics_auth_token=(getenv("METRICS_AUTH_TOKEN") or "").strip() or None,
    )
