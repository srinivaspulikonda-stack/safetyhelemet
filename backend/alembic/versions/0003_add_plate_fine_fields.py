"""Add bike license plate number and fine filing columns to vehicle_captures.

Revision ID: 0003_add_plate_fine_fields
Revises: 0002_add_vehicle_captures
Create Date: 2026-12-25
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_add_plate_fine_fields"
down_revision: Union[str, None] = "0002_add_vehicle_captures"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("vehicle_captures", sa.Column("plate_number", sa.String(length=32), nullable=True))
    op.add_column("vehicle_captures", sa.Column("plate_crop_source", sa.String(length=40), nullable=True))
    op.add_column(
        "vehicle_captures",
        sa.Column("fine_status", sa.String(length=30), nullable=False, server_default="Pending Review"),
    )
    op.add_column("vehicle_captures", sa.Column("fine_notes", sa.String(length=255), nullable=True))


def downgrade() -> None:
    op.drop_column("vehicle_captures", "fine_notes")
    op.drop_column("vehicle_captures", "fine_status")
    op.drop_column("vehicle_captures", "plate_crop_source")
    op.drop_column("vehicle_captures", "plate_number")
