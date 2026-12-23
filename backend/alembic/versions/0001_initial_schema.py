"""Initial schema: admins, detection_records, safety_alerts

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-23
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "admins",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("username", sa.String(length=50), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username", name="uq_admins_username"),
        sa.UniqueConstraint("email", name="uq_admins_email"),
    )
    op.create_index("idx_admins_created_at", "admins", ["created_at"], unique=False)

    op.create_table(
        "detection_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("detection_type", sa.String(length=30), nullable=False),
        sa.Column("total_workers", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("helmet_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("no_helmet_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("compliance_percentage", sa.Numeric(precision=5, scale=2), nullable=False, server_default="0.00"),
        sa.Column("violation_status", sa.String(length=30), nullable=False, server_default="No Workers Detected"),
        sa.Column("original_file_path", sa.String(length=512), nullable=True),
        sa.Column("processed_file_path", sa.String(length=512), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_detection_records_created_at", "detection_records", ["created_at"], unique=False)
    op.create_index("idx_detection_records_type", "detection_records", ["detection_type"], unique=False)
    op.create_index("idx_detection_records_status", "detection_records", ["violation_status"], unique=False)

    op.create_table(
        "safety_alerts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.Integer(), nullable=False),
        sa.Column("alert_message", sa.String(length=255), nullable=False),
        sa.Column("alert_status", sa.String(length=20), nullable=False, server_default="Pending"),
        sa.Column("captured_image_path", sa.String(length=512), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detection_records.id"],
            name="fk_safety_alerts_detection",
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_safety_alerts_detection_id", "safety_alerts", ["detection_id"], unique=False)
    op.create_index("idx_safety_alerts_status", "safety_alerts", ["alert_status"], unique=False)
    op.create_index("idx_safety_alerts_created_at", "safety_alerts", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("idx_safety_alerts_created_at", table_name="safety_alerts")
    op.drop_index("idx_safety_alerts_status", table_name="safety_alerts")
    op.drop_index("idx_safety_alerts_detection_id", table_name="safety_alerts")
    op.drop_table("safety_alerts")

    op.drop_index("idx_detection_records_status", table_name="detection_records")
    op.drop_index("idx_detection_records_type", table_name="detection_records")
    op.drop_index("idx_detection_records_created_at", table_name="detection_records")
    op.drop_table("detection_records")

    op.drop_index("idx_admins_created_at", table_name="admins")
    op.drop_table("admins")
