"""Image, video, live camera detection, model status, and detection history routes."""

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.detection import (
    DeleteRecordResponse,
    DetectionHistoryDetailResponse,
    ImageDetectionResponse,
    LiveDetectionResponse,
    ModelStatusResponse,
    PaginatedHistoryResponse,
    VideoDetectionResponse,
)
from app.services.detection_service import (
    delete_detection_record,
    get_detection_detail,
    list_detection_history,
    process_image_detection,
    process_live_frame,
    process_video_detection,
)
from app.services.detector import helmet_detector

router = APIRouter(prefix="/detection", tags=["Detection"])


@router.get("/model-status", response_model=ModelStatusResponse)
def model_status(
    _admin: Admin = Depends(get_current_admin),
) -> ModelStatusResponse:
    return ModelStatusResponse(**helmet_detector.get_status())


@router.post("/image", response_model=ImageDetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> ImageDetectionResponse:
    return await process_image_detection(file, db)


@router.post("/video", response_model=VideoDetectionResponse)
async def detect_video(
    file: UploadFile = File(...),
    frame_skip: Optional[int] = Form(default=None, ge=1, le=10),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> VideoDetectionResponse:
    return await process_video_detection(file, db, frame_skip=frame_skip)


@router.post("/live", response_model=LiveDetectionResponse)
async def detect_live(
    file: UploadFile = File(...),
    session_id: str = Form(default="default"),
    db: Session = Depends(get_db),
    current_admin: Admin = Depends(get_current_admin),
) -> LiveDetectionResponse:
    return await process_live_frame(
        file,
        db,
        admin_id=current_admin.id,
        session_id=session_id,
    )


@router.get("/history", response_model=PaginatedHistoryResponse)
def get_history(
    search: Optional[str] = Query(default=None, max_length=100),
    detection_type: Optional[str] = Query(default=None),
    violation_status: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=100),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PaginatedHistoryResponse:
    return list_detection_history(
        db,
        search=search,
        detection_type=detection_type,
        violation_status=violation_status,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        page=page,
        page_size=page_size,
    )


@router.get("/history/{detection_id}", response_model=DetectionHistoryDetailResponse)
def get_history_item(
    detection_id: int,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> DetectionHistoryDetailResponse:
    return get_detection_detail(db, detection_id)


@router.delete("/history/{detection_id}", response_model=DeleteRecordResponse)
def delete_history_item(
    detection_id: int,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> DeleteRecordResponse:
    delete_detection_record(db, detection_id)
    return DeleteRecordResponse(
        message="Detection record deleted successfully.",
        deleted_id=detection_id,
    )
