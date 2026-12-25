from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel


class VehicleCaptureResponse(BaseModel):
    id: int
    detection_id: Optional[int] = None
    alert_id: Optional[int] = None
    source_type: str
    vehicle_type: str
    confidence: float
    captured_image_url: Optional[str] = None
    cropped_image_url: Optional[str] = None
    cropped_filename: Optional[str] = None
    captured_filename: Optional[str] = None
    created_at: datetime


class PaginatedVehiclesResponse(BaseModel):
    items: List[VehicleCaptureResponse]
    total: int
    type_counts: Dict[str, int]
    page: int
    page_size: int
    total_pages: int
