"""Add vehicle_captures table for storing detected vehicle snapshots and crops.

Revision ID: 0002_add_vehicle_captures
Revises: 0001_initial_schema
Create Date: 2026-12-25
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_add_vehicle_captures"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "vehicle_captures",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.Integer(), nullable=True),
        sa.Column("alert_id", sa.Integer(), nullable=True),
        sa.Column("source_type", sa.String(length=30), nullable=False),
        sa.Column("vehicle_type", sa.String(length=30), nullable=False),
        sa.Column("confidence", sa.Numeric(precision=5, scale=2), nullable=False, server_default="0.00"),
        sa.Column("captured_image_path", sa.String(length=512), nullable=True),
        sa.Column("cropped_image_path", sa.String(length=512), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detection_records.id"],
            name="fk_vehicle_captures_detection",
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["alert_id"],
            ["safety_alerts.id"],
            name="fk_vehicle_captures_alert",
            onupdate="CASCADE",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_vehicle_captures_created_at", "vehicle_captures", ["created_at"], unique=False)
    op.create_index("idx_vehicle_captures_source_type", "vehicle_captures", ["source_type"], unique=False)
    op.create_index("idx_vehicle_captures_vehicle_type", "vehicle_captures", ["vehicle_type"], unique=False)
    op.create_index("idx_vehicle_captures_detection_id", "vehicle_captures", ["detection_id"], unique=False)
    op.create_index("idx_vehicle_captures_alert_id", "vehicle_captures", ["alert_id"], unique=False)


def downgrade() -> None:
    op.drop_index("idx_vehicle_captures_alert_id", table_name="vehicle_captures")
    op.drop_index("idx_vehicle_captures_detection_id", table_name="vehicle_captures")
    op.drop_index("idx_vehicle_captures_vehicle_type", table_name="vehicle_captures")
    op.drop_index("idx_vehicle_captures_source_type", table_name="vehicle_captures")
    op.drop_index("idx_vehicle_captures_created_at", table_name="vehicle_captures")
    op.drop_table("vehicle_captures")
