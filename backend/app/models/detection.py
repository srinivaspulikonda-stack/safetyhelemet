from datetime import datetime
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import DateTime, Index, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import ViolationStatus
from app.database.base import Base
from app.models.admin import utc_now_naive

if TYPE_CHECKING:
    from app.models.alert import SafetyAlert
    from app.models.detection_event import DetectionEvent


class DetectionRecord(Base):
    __tablename__ = "detection_records"
    __table_args__ = (
        Index("idx_detection_records_created_at", "created_at"),
        Index("idx_detection_records_type", "detection_type"),
        Index("idx_detection_records_status", "violation_status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_type: Mapped[str] = mapped_column(String(30), nullable=False)
    total_workers: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    helmet_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    no_helmet_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    uncertain_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    compliance_percentage: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False, default=0.00)
    violation_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default=ViolationStatus.NO_WORKERS.value
    )
    original_file_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    processed_file_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)

    alerts: Mapped[List["SafetyAlert"]] = relationship(
        "SafetyAlert",
        back_populates="detection",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    events: Mapped[List["DetectionEvent"]] = relationship(
        "DetectionEvent",
        back_populates="detection",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
