"""Add transactional outbox table ``lms_delivery_outbox``.

Down-revision: ``20261227_0005`` (termination_delivery_events)

Reason
------
Enqueues outbound LMS callback deliveries (LTI 1.3 AGS / webhook) inside
the same ``SELECT ... FOR UPDATE`` database transaction as
``apply_transition`` when an ``ExamSession`` transitions to ``terminated``
or ``completed``, preventing dropped notifications on crashes and
supporting idempotent retries with exponential backoff and dead-lettering.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20261228_0006"
down_revision = "20261227_0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_type WHERE typname = 'lms_delivery_status'
                ) THEN
                    CREATE TYPE lms_delivery_status AS ENUM (
                        'pending',
                        'delivered',
                        'failed_retrying',
                        'dead_letter'
                    );
                END IF;
            END
            $$;
            """
        )
        op.execute(
            """
            CREATE TABLE IF NOT EXISTS lms_delivery_outbox (
                id UUID PRIMARY KEY,
                exam_session_id UUID NOT NULL REFERENCES exam_sessions(id) ON DELETE CASCADE,
                target_status VARCHAR(32) NOT NULL,
                idempotency_key VARCHAR(128) NOT NULL UNIQUE,
                status lms_delivery_status NOT NULL DEFAULT 'pending',
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                last_error VARCHAR(1024),
                last_http_status INTEGER,
                delivered_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT ck_lms_delivery_outbox_attempt_nonneg CHECK (attempt_count >= 0),
                CONSTRAINT ck_lms_delivery_outbox_max_attempts_pos CHECK (max_attempts >= 1)
            )
            """
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS "
            "ix_lms_delivery_outbox_status_next_attempt "
            "ON lms_delivery_outbox (status, next_attempt_at)"
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS "
            "ix_lms_delivery_outbox_session_created "
            "ON lms_delivery_outbox (exam_session_id, created_at)"
        )
    else:
        op.create_table(
            "lms_delivery_outbox",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column(
                "exam_session_id",
                sa.Uuid(),
                sa.ForeignKey("exam_sessions.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("target_status", sa.String(length=32), nullable=False),
            sa.Column(
                "idempotency_key",
                sa.String(length=128),
                nullable=False,
                unique=True,
            ),
            sa.Column(
                "status",
                sa.Enum(
                    "pending",
                    "delivered",
                    "failed_retrying",
                    "dead_letter",
                    name="lms_delivery_status",
                ),
                nullable=False,
                server_default="pending",
            ),
            sa.Column(
                "attempt_count", sa.Integer(), nullable=False, server_default="0"
            ),
            sa.Column(
                "max_attempts", sa.Integer(), nullable=False, server_default="5"
            ),
            sa.Column(
                "next_attempt_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.Column("last_error", sa.String(length=1024), nullable=True),
            sa.Column("last_http_status", sa.Integer(), nullable=True),
            sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.CheckConstraint(
                "attempt_count >= 0",
                name="ck_lms_delivery_outbox_attempt_nonneg",
            ),
            sa.CheckConstraint(
                "max_attempts >= 1",
                name="ck_lms_delivery_outbox_max_attempts_pos",
            ),
        )
        op.create_index(
            "ix_lms_delivery_outbox_status_next_attempt",
            "lms_delivery_outbox",
            ["status", "next_attempt_at"],
        )
        op.create_index(
            "ix_lms_delivery_outbox_session_created",
            "lms_delivery_outbox",
            ["exam_session_id", "created_at"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    op.execute("DROP INDEX IF EXISTS ix_lms_delivery_outbox_session_created")
    op.execute("DROP INDEX IF EXISTS ix_lms_delivery_outbox_status_next_attempt")
    op.drop_table("lms_delivery_outbox")
    if bind.dialect.name == "postgresql":
        op.execute("DROP TYPE IF EXISTS lms_delivery_status")
