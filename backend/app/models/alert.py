from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import ALERT_MESSAGE, AlertStatus
from app.database.base import Base
from app.models.admin import utc_now_naive

if TYPE_CHECKING:
    from app.models.detection import DetectionRecord


class SafetyAlert(Base):
    __tablename__ = "safety_alerts"
    __table_args__ = (
        Index("idx_safety_alerts_detection_id", "detection_id"),
        Index("idx_safety_alerts_status", "alert_status"),
        Index("idx_safety_alerts_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("detection_records.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
    )
    alert_message: Mapped[str] = mapped_column(String(255), nullable=False, default=ALERT_MESSAGE)
    alert_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=AlertStatus.PENDING.value
    )
    captured_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)

    detection: Mapped["DetectionRecord"] = relationship("DetectionRecord", back_populates="alerts")
