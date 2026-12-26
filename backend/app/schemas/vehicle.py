from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


FineStatusLiteral = Literal["Pending Review", "Fine Filed", "Dismissed"]


class VehicleCaptureResponse(BaseModel):
    id: int
    detection_id: Optional[int] = None
    alert_id: Optional[int] = None
    source_type: str
    vehicle_type: str
    confidence: float
    plate_number: Optional[str] = None
    plate_crop_source: Optional[str] = None
    fine_status: str = "Pending Review"
    fine_notes: Optional[str] = None
    captured_image_url: Optional[str] = None
    cropped_image_url: Optional[str] = None
    cropped_filename: Optional[str] = None
    captured_filename: Optional[str] = None
    created_at: datetime


class UpdatePlateFineRequest(BaseModel):
    plate_number: Optional[str] = Field(default=None, max_length=32)
    fine_status: Optional[FineStatusLiteral] = None
    fine_notes: Optional[str] = Field(default=None, max_length=255)


class PaginatedVehiclesResponse(BaseModel):
    items: List[VehicleCaptureResponse]
    total: int
    type_counts: Dict[str, int]
    fine_status_counts: Dict[str, int] = Field(default_factory=dict)
    page: int
    page_size: int
    total_pages: int
