"""Add append-only ``termination_delivery_events`` table.

Down-revision: ``20261226_0004`` (drop termination_records session unique)

Reason
------
``termination_records`` rows are strictly immutable (ORM listeners +
PostgreSQL ``termination_record_immutable`` trigger), so their legacy
delivery columns stay permanently ``pending`` / ``NULL`` after insert.
This table records every delivery transition (``sent``,
``acknowledged``, ``failed``) for both ``client`` and ``lms`` channels
as append-only audit rows linked to ``termination_records.id``.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20261227_0005"
down_revision = "20261226_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            """
            CREATE TABLE IF NOT EXISTS termination_delivery_events (
                id UUID PRIMARY KEY,
                termination_record_id UUID NOT NULL REFERENCES termination_records(id) ON DELETE RESTRICT,
                channel VARCHAR(16) NOT NULL,
                status delivery_status NOT NULL,
                answered_questions INTEGER,
                detail VARCHAR(512),
                occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT ck_termination_delivery_event_channel CHECK (channel IN ('client', 'lms')),
                CONSTRAINT ck_termination_delivery_event_answered_nonnegative CHECK (answered_questions IS NULL OR answered_questions >= 0)
            )
            """
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS "
            "ix_termination_delivery_events_record_occurred "
            "ON termination_delivery_events (termination_record_id, occurred_at)"
        )
        op.execute(
            """
            CREATE OR REPLACE FUNCTION prevent_termination_delivery_event_mutation()
            RETURNS trigger AS $$
            BEGIN
                RAISE EXCEPTION 'termination delivery events are immutable';
            END;
            $$ LANGUAGE plpgsql
            """
        )
        op.execute(
            "DROP TRIGGER IF EXISTS termination_delivery_event_immutable "
            "ON termination_delivery_events"
        )
        op.execute(
            """
            CREATE TRIGGER termination_delivery_event_immutable
            BEFORE UPDATE OR DELETE ON termination_delivery_events
            FOR EACH ROW EXECUTE FUNCTION prevent_termination_delivery_event_mutation()
            """
        )
    else:
        op.create_table(
            "termination_delivery_events",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column(
                "termination_record_id",
                sa.Uuid(),
                sa.ForeignKey("termination_records.id", ondelete="RESTRICT"),
                nullable=False,
            ),
            sa.Column("channel", sa.String(length=16), nullable=False),
            sa.Column(
                "status",
                sa.Enum("pending", "sent", "acknowledged", "failed", name="delivery_status"),
                nullable=False,
            ),
            sa.Column("answered_questions", sa.Integer(), nullable=True),
            sa.Column("detail", sa.String(length=512), nullable=True),
            sa.Column(
                "occurred_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.CheckConstraint(
                "channel IN ('client', 'lms')",
                name="ck_termination_delivery_event_channel",
            ),
            sa.CheckConstraint(
                "answered_questions IS NULL OR answered_questions >= 0",
                name="ck_termination_delivery_event_answered_nonnegative",
            ),
        )
        op.create_index(
            "ix_termination_delivery_events_record_occurred",
            "termination_delivery_events",
            ["termination_record_id", "occurred_at"],
            unique=False,
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP TRIGGER IF EXISTS termination_delivery_event_immutable "
            "ON termination_delivery_events"
        )
        op.execute(
            "DROP FUNCTION IF EXISTS prevent_termination_delivery_event_mutation()"
        )
        op.execute("DROP TABLE IF EXISTS termination_delivery_events")
    else:
        op.drop_index(
            "ix_termination_delivery_events_record_occurred",
            table_name="termination_delivery_events",
        )
        op.drop_table("termination_delivery_events")
