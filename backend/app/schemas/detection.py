from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ModelStatusResponse(BaseModel):
    model_configured: bool
    model_path: str
    device: str
    class_names: Dict[str, str] = Field(default_factory=dict)
    mapped_helmet_classes: List[str] = Field(default_factory=list)
    mapped_no_helmet_classes: List[str] = Field(default_factory=list)
    unmapped_classes: List[str] = Field(default_factory=list)
    load_error: Optional[str] = None
    message: str
    instructions: List[str] = Field(default_factory=list)


class BoundingBoxDetection(BaseModel):
    label: str
    raw_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    nx1: float
    ny1: float
    nx2: float
    ny2: float
    track_id: Optional[int] = None


class AlertSummary(BaseModel):
    id: int
    detection_id: int
    alert_message: str
    alert_status: str
    captured_image_url: Optional[str] = None
    created_at: datetime


class ImageDetectionResponse(BaseModel):
    id: int
    detection_type: str
    total_workers: int
    helmet_count: int
    no_helmet_count: int
    average_confidence: float
    compliance_percentage: float
    violation_status: str
    original_image_url: Optional[str] = None
    processed_image_url: str
    processed_filename: str
    detections: List[BoundingBoxDetection]
    alert: Optional[AlertSummary] = None
    created_at: datetime


class VideoDetectionResponse(BaseModel):
    id: int
    detection_type: str
    total_workers: int
    helmet_count: int
    no_helmet_count: int
    frame_detections_total: int
    helmet_frame_detections: int
    no_helmet_frame_detections: int
    peak_workers_in_frame: int
    peak_no_helmet_in_frame: int
    average_confidence: float
    compliance_percentage: float
    violation_status: str
    total_frames: int
    frames_processed: int
    frame_skip: int
    fps: float
    duration_seconds: float
    codec: str
    original_video_url: Optional[str] = None
    processed_video_url: str
    processed_filename: str
    alerts_created: int
    alerts: List[AlertSummary]
    created_at: datetime


class LiveDetectionResponse(BaseModel):
    session_id: str
    total_workers: int
    helmet_count: int
    no_helmet_count: int
    average_confidence: float
    compliance_percentage: float
    violation_status: str
    detections: List[BoundingBoxDetection]
    warning_active: bool
    warning_message: Optional[str] = None
    record_saved: bool
    record_id: Optional[int] = None
    alert_created: bool
    cooldown_active: bool
    cooldown_remaining_seconds: int
    alert: Optional[AlertSummary] = None
    processed_image_url: Optional[str] = None
    frame_width: int
    frame_height: int
    processing_ms: float


class DetectionRecordItem(BaseModel):
    id: int
    detection_type: str
    total_workers: int
    helmet_count: int
    no_helmet_count: int
    compliance_percentage: float
    violation_status: str
    original_file_path: Optional[str] = None
    processed_file_path: Optional[str] = None
    original_file_url: Optional[str] = None
    processed_file_url: Optional[str] = None
    created_at: datetime


class DetectionHistoryDetailResponse(DetectionRecordItem):
    alerts: List[AlertSummary] = Field(default_factory=list)


class PaginatedHistoryResponse(BaseModel):
    items: List[DetectionRecordItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class DeleteRecordResponse(BaseModel):
    message: str
    deleted_id: int
