"""Drop unique constraint on ``termination_records.exam_session_id``.

Down-revision: ``20260823_0003`` (termination flag nullable)

Reason
------
With ``REINSTATED -> TERMINATED`` enabled (Step 4, Part B-3), a single
``ExamSession`` can be terminated, reinstated via proctor overturn, and
terminated again on a subsequent violation.  Because
``termination_records`` rows are append-only and immutable (enforced by
both the ORM listener and the ``termination_record_immutable`` trigger),
each termination must INSERT a new row linked to its own
``triggering_flag_id`` rather than updating the earlier record.

This migration:

1. Drops the unnamed PostgreSQL unique constraint
   ``termination_records_exam_session_id_key`` (``IF EXISTS`` so fresh
   databases built from updated ``Base.metadata`` also upgrade cleanly).
2. Creates a non-unique composite index
   ``ix_termination_records_exam_session_created`` on
   ``(exam_session_id, created_at)`` for chronological termination
   history lookups.
"""

from alembic import op


revision = "20261226_0004"
down_revision = "20260823_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        # Discover the UNIQUE constraint on termination_records(exam_session_id)
        # via pg_constraint rather than hard-coding Postgres's default name,
        # so renamed constraints are still dropped and fresh databases (built
        # from updated Base.metadata without unique=True) are a clean no-op.
        op.execute(
            """
            DO $$
            DECLARE
                v_conname text;
            BEGIN
                FOR v_conname IN
                    SELECT c.conname
                    FROM pg_constraint c
                    JOIN pg_class t ON t.oid = c.conrelid
                    JOIN pg_namespace n ON n.oid = t.relnamespace
                    WHERE n.nspname = current_schema()
                      AND t.relname = 'termination_records'
                      AND c.contype = 'u'
                      AND (
                          SELECT array_agg(a.attname::text ORDER BY a.attnum)
                          FROM pg_attribute a
                          WHERE a.attrelid = t.oid
                            AND a.attnum = ANY(c.conkey)
                      ) = ARRAY['exam_session_id']
                LOOP
                    EXECUTE format(
                        'ALTER TABLE termination_records DROP CONSTRAINT %I',
                        v_conname
                    );
                END LOOP;
            END $$
            """
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS "
            "ix_termination_records_exam_session_created "
            "ON termination_records (exam_session_id, created_at)"
        )
    else:
        with op.batch_alter_table("termination_records") as batch_op:
            batch_op.create_index(
                "ix_termination_records_exam_session_created",
                ["exam_session_id", "created_at"],
                unique=False,
            )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP INDEX IF EXISTS ix_termination_records_exam_session_created"
        )
        op.execute(
            "ALTER TABLE termination_records "
            "ADD CONSTRAINT termination_records_exam_session_id_key "
            "UNIQUE (exam_session_id)"
        )
    else:
        with op.batch_alter_table("termination_records") as batch_op:
            batch_op.drop_index("ix_termination_records_exam_session_created")
