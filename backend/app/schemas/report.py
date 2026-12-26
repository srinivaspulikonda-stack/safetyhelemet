from typing import List, Optional

from pydantic import BaseModel


class ReportSummaryResponse(BaseModel):
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    total_detections: int
    total_workers: int
    total_helmet_detections: int
    total_no_helmet_detections: int
    total_uncertain_detections: int = 0
    total_violations: int
    safety_compliance_percentage: float
    image_detections: int
    video_detections: int
    live_detections: int
    pending_alerts: int
    reviewed_alerts: int
    resolved_alerts: int


class PeriodReportPoint(BaseModel):
    period: str
    label: str
    detections: int
    total_workers: int
    helmet_count: int
    no_helmet_count: int
    uncertain_count: int = 0
    violations: int
    compliance_percentage: float


class PeriodReportResponse(BaseModel):
    granularity: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    items: List[PeriodReportPoint]
