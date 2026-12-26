from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base
from app.models.admin import utc_now_naive


class VehicleCapture(Base):
    __tablename__ = "vehicle_captures"
    __table_args__ = (
        Index("idx_vehicle_captures_created_at", "created_at"),
        Index("idx_vehicle_captures_source_type", "source_type"),
        Index("idx_vehicle_captures_vehicle_type", "vehicle_type"),
        Index("idx_vehicle_captures_detection_id", "detection_id"),
        Index("idx_vehicle_captures_alert_id", "alert_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("detection_records.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
    )
    alert_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("safety_alerts.id", ondelete="SET NULL", onupdate="CASCADE"),
        nullable=True,
    )
    source_type: Mapped[str] = mapped_column(String(30), nullable=False)
    vehicle_type: Mapped[str] = mapped_column(String(30), nullable=False, default="Motorcycle")
    confidence: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False, default=0.00)
    plate_number: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    plate_crop_source: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    fine_status: Mapped[str] = mapped_column(String(30), nullable=False, default="Pending Review")
    fine_notes: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    captured_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    cropped_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)
