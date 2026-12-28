"""CLI entrypoint for scheduled evidence retention deletion.

Usage::

    python -m proctoring_engine.retention --batch-size 100
    python -m proctoring_engine.retention --batch-size 100 --max-batches 50
    python -m proctoring_engine.retention --dry-run

Designed to be invoked by ``k8s/13-cronjob-retention.yaml`` on a daily
schedule. Enforces the production ``USE_HARDCODED_POLICY`` boot guard,
fails closed if S3 settings are missing (never falls back to an
in-memory store for real deletion), deletes expired ``EvidenceArtifact``
blobs before their DB rows without touching immutable audit tables
(``termination_records`` / ``termination_delivery_events``), and
disposes DB/storage clients unconditionally in ``finally:``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from os import getenv
from typing import Callable, Sequence

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from proctoring_engine.config import Settings, assert_policy_config_safe, get_settings
from proctoring_engine.database import build_engine
from proctoring_engine.evidence import (
    EvidenceStore,
    S3EvidenceStore,
    get_evidence_store_settings,
    run_retention_deletion,
)
from proctoring_engine.models import EvidenceArtifact

logger = logging.getLogger(__name__)


def _parse_positive_int_arg(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _parse_env_positive_int(
    name: str, *, default: int | None = None
) -> int | None:
    raw = getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {raw!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Delete expired evidence blobs and metadata rows in bounded batches."
    )
    parser.add_argument(
        "--batch-size",
        type=_parse_positive_int_arg,
        default=None,
        help="Maximum EvidenceArtifact rows deleted per transaction batch (default: 100).",
    )
    parser.add_argument(
        "--max-batches",
        type=_parse_positive_int_arg,
        default=None,
        help="Optional cap on batches processed in one run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count expired EvidenceArtifact rows without deleting blobs or rows.",
    )
    return parser


def _count_expired_artifacts(db: Session, now: datetime) -> int:
    stmt = select(func.count(EvidenceArtifact.id)).where(
        EvidenceArtifact.retention_expires_at < now
    )
    return int(db.execute(stmt).scalar_one())


def run_retention_job(
    *,
    settings: Settings | None = None,
    batch_size: int = 100,
    max_batches: int | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
    engine_factory: Callable[[str], Engine] = build_engine,
    store_factory: Callable[[], EvidenceStore] | None = None,
) -> int:
    """Execute one retention deletion pass and return a POSIX exit code."""
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if max_batches is not None and (isinstance(max_batches, bool) or max_batches < 1):
        raise ValueError(f"max_batches must be >= 1, got {max_batches!r}")

    resolved_settings = settings or get_settings()
    assert_policy_config_safe(resolved_settings)

    run_at = now or datetime.now(timezone.utc)
    engine: Engine | None = None
    db: Session | None = None
    store: EvidenceStore | None = None

    try:
        if not dry_run:
            if store_factory is not None:
                store = store_factory()
            else:
                evidence_settings = get_evidence_store_settings()
                store = S3EvidenceStore(evidence_settings)

        engine = engine_factory(resolved_settings.database_url)
        session_factory = sessionmaker(
            bind=engine, autoflush=False, expire_on_commit=False
        )
        db = session_factory()

        if dry_run:
            expired_count = _count_expired_artifacts(db, run_at)
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "retention_deletion_dry_run",
                        "expired_artifacts": expired_count,
                        "now": run_at.isoformat(),
                    },
                    separators=(",", ":"),
                ),
            )
            return 0

        assert store is not None
        result = run_retention_deletion(
            db,
            store,
            now=run_at,
            batch_size=batch_size,
            max_batches=max_batches,
        )
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "retention_deletion_complete",
                    "artifacts_deleted": result.artifacts_deleted,
                    "storage_errors": result.storage_errors,
                    "row_errors": result.row_errors,
                    "commit_failed": result.commit_failed,
                    "batch_size": batch_size,
                    "max_batches": max_batches,
                    "now": run_at.isoformat(),
                },
                separators=(",", ":"),
            ),
        )
        has_error = (
            result.storage_errors > 0
            or result.row_errors > 0
            or result.commit_failed
        )
        return 1 if has_error else 0
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                logger.exception("Failed closing retention DB session.")
        if store is not None:
            close_store = getattr(store, "close", None)
            if callable(close_store):
                try:
                    close_store()
                except Exception:
                    logger.exception("Failed closing retention evidence store.")
        if engine is not None:
            try:
                engine.dispose()
            except Exception:
                logger.exception("Failed disposing retention DB engine.")


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = _build_parser().parse_args(argv)
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else _parse_env_positive_int("RETENTION_BATCH_SIZE", default=100)
    )
    max_batches = (
        args.max_batches
        if args.max_batches is not None
        else _parse_env_positive_int("RETENTION_MAX_BATCHES", default=None)
    )
    assert batch_size is not None
    return run_retention_job(
        batch_size=batch_size,
        max_batches=max_batches,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
