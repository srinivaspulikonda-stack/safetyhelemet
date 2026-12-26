"""Add uncertain_count to detection_records and create detection_events table.

Revision ID: 0004_detection_events_uncertain
Revises: 0003_add_plate_fine_fields
Create Date: 2026-12-27

Non-destructive, additive migration:
- Adds `uncertain_count` (INTEGER NOT NULL DEFAULT 0) to `detection_records`.
- Creates `detection_events` for per-worker tracked detection audit history.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_detection_events_uncertain"
down_revision: Union[str, None] = "0003_add_plate_fine_fields"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "detection_records",
        sa.Column("uncertain_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.create_table(
        "detection_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.Integer(), nullable=False),
        sa.Column("alert_id", sa.Integer(), nullable=True),
        sa.Column("camera_id", sa.String(length=64), nullable=True),
        sa.Column("track_id", sa.Integer(), nullable=True),
        sa.Column("detection_class", sa.String(length=30), nullable=False),
        sa.Column("confidence", sa.Numeric(precision=5, scale=2), nullable=False, server_default="0.00"),
        sa.Column("bbox_x1", sa.Numeric(precision=8, scale=2), nullable=False, server_default="0.00"),
        sa.Column("bbox_y1", sa.Numeric(precision=8, scale=2), nullable=False, server_default="0.00"),
        sa.Column("bbox_x2", sa.Numeric(precision=8, scale=2), nullable=False, server_default="0.00"),
        sa.Column("bbox_y2", sa.Numeric(precision=8, scale=2), nullable=False, server_default="0.00"),
        sa.Column("event_status", sa.String(length=30), nullable=False, server_default="Confirmed"),
        sa.Column("violation_status", sa.String(length=30), nullable=False, server_default="Uncertain"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detection_records.id"],
            name="fk_detection_events_detection",
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["alert_id"],
            ["safety_alerts.id"],
            name="fk_detection_events_alert",
            onupdate="CASCADE",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_detection_events_detection_id", "detection_events", ["detection_id"], unique=False)
    op.create_index("idx_detection_events_alert_id", "detection_events", ["alert_id"], unique=False)
    op.create_index("idx_detection_events_class", "detection_events", ["detection_class"], unique=False)
    op.create_index("idx_detection_events_camera_id", "detection_events", ["camera_id"], unique=False)
    op.create_index("idx_detection_events_created_at", "detection_events", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("idx_detection_events_created_at", table_name="detection_events")
    op.drop_index("idx_detection_events_camera_id", table_name="detection_events")
    op.drop_index("idx_detection_events_class", table_name="detection_events")
    op.drop_index("idx_detection_events_alert_id", table_name="detection_events")
    op.drop_index("idx_detection_events_detection_id", table_name="detection_events")
    op.drop_table("detection_events")
    op.drop_column("detection_records", "uncertain_count")
