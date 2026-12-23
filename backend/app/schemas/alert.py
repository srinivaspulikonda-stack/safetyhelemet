from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel

from app.core.constants import AlertStatus


class AlertItemResponse(BaseModel):
    id: int
    detection_id: int
    detection_type: str
    violation_type: str
    alert_message: str
    alert_status: str
    captured_image_url: Optional[str] = None
    captured_image_path: Optional[str] = None
    helmet_count: int
    no_helmet_count: int
    total_workers: int
    compliance_percentage: float
    created_at: datetime


class PaginatedAlertsResponse(BaseModel):
    items: List[AlertItemResponse]
    total: int
    pending_count: int
    reviewed_count: int
    resolved_count: int
    page: int
    page_size: int
    total_pages: int


class UpdateAlertStatusRequest(BaseModel):
    alert_status: AlertStatus
