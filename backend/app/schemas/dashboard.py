from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


class DailyViolationPoint(BaseModel):
    date: str
    helmet_count: int
    no_helmet_count: int
    uncertain_count: int = 0
    total_workers: int
    violations: int


class WeeklyStatPoint(BaseModel):
    week_label: str
    start_date: str
    end_date: str
    detections: int
    helmet_count: int
    no_helmet_count: int
    uncertain_count: int = 0
    total_workers: int
    compliance_percentage: float


class DashboardStatisticsResponse(BaseModel):
    total_detections: int
    total_workers_detected: int
    total_helmet_detections: int
    total_no_helmet_detections: int
    total_uncertain_detections: int = 0
    total_safety_violations: int
    pending_alerts_count: int
    safety_compliance_percentage: float
    daily_violations: List[DailyViolationPoint]
    weekly_statistics: List[WeeklyStatPoint]


class RecentDetectionItem(BaseModel):
    id: int
    detection_type: str
    total_workers: int
    helmet_count: int
    no_helmet_count: int
    uncertain_count: int = 0
    compliance_percentage: float
    violation_status: str
    processed_image_url: Optional[str] = None
    created_at: datetime


class RecentAlertItem(BaseModel):
    id: int
    detection_id: int
    alert_message: str
    alert_status: str
    detection_type: str
    captured_image_url: Optional[str] = None
    created_at: datetime


class RecentActivityResponse(BaseModel):
    recent_detections: List[RecentDetectionItem]
    recent_alerts: List[RecentAlertItem]
