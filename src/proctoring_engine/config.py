"""Environment-backed application settings with no import-time side effects."""

from __future__ import annotations

from dataclasses import dataclass
from os import getenv

from dotenv import load_dotenv


_NON_DEV_ENVS: frozenset[str] = frozenset({"staging", "prod", "production"})


@dataclass(frozen=True, slots=True)
class Settings:
    """Configuration required by the service and schema tooling."""

    database_url: str
    app_env: str
    use_hardcoded_policy: bool = True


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
    if (
        settings.app_env.strip().lower() in _NON_DEV_ENVS
        and settings.use_hardcoded_policy
    ):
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
    )
