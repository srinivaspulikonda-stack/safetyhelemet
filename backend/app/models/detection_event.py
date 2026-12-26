from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base
from app.models.admin import utc_now_naive

if TYPE_CHECKING:
    from app.models.detection import DetectionRecord


class DetectionEvent(Base):
    """Per-worker detection event linked to a saved DetectionRecord."""

    __tablename__ = "detection_events"
    __table_args__ = (
        Index("idx_detection_events_detection_id", "detection_id"),
        Index("idx_detection_events_alert_id", "alert_id"),
        Index("idx_detection_events_class", "detection_class"),
        Index("idx_detection_events_camera_id", "camera_id"),
        Index("idx_detection_events_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("detection_records.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
    )
    alert_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("safety_alerts.id", ondelete="SET NULL", onupdate="CASCADE"),
        nullable=True,
    )
    camera_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detection_class: Mapped[str] = mapped_column(String(30), nullable=False)
    confidence: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False, default=0.00)
    bbox_x1: Mapped[float] = mapped_column(Numeric(8, 2), nullable=False, default=0.00)
    bbox_y1: Mapped[float] = mapped_column(Numeric(8, 2), nullable=False, default=0.00)
    bbox_x2: Mapped[float] = mapped_column(Numeric(8, 2), nullable=False, default=0.00)
    bbox_y2: Mapped[float] = mapped_column(Numeric(8, 2), nullable=False, default=0.00)
    event_status: Mapped[str] = mapped_column(String(30), nullable=False, default="Confirmed")
    violation_status: Mapped[str] = mapped_column(String(30), nullable=False, default="Uncertain")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)

    detection: Mapped["DetectionRecord"] = relationship("DetectionRecord", back_populates="events")
