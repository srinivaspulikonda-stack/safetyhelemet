"""Image, video, live camera detection, model status, and detection history routes."""

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.detection import (
    BulkDeleteRequest,
    BulkDeleteResponse,
    DeleteRecordResponse,
    DetectionHistoryDetailResponse,
    ImageDetectionResponse,
    LiveDetectionResponse,
    LiveSessionResetRequest,
    LiveSessionResetResponse,
    ModelStatusResponse,
    PaginatedEventsResponse,
    PaginatedHistoryResponse,
    VideoDetectionResponse,
)
from app.services.detection_service import (
    bulk_delete_detection_records,
    delete_detection_record,
    delete_filtered_detection_records,
    get_detection_detail,
    list_detection_events,
    list_detection_history,
    process_image_detection,
    process_live_frame,
    process_video_detection,
    reset_live_session,
)
from app.services.detector import helmet_detector, plate_detector, plate_ocr, vehicle_detector
from app.core.config import get_settings

router = APIRouter(prefix="/detection", tags=["Detection"])


@router.get("/model-status", response_model=ModelStatusResponse)
def model_status(
    _admin: Admin = Depends(get_current_admin),
) -> ModelStatusResponse:
    settings = get_settings()
    helmet_status = helmet_detector.get_status()
    veh_status = vehicle_detector.get_status()
    plt_status = plate_detector.get_status()
    ocr_info = plate_ocr.get_status(probe=False)
    return ModelStatusResponse(
        **helmet_status,
        enable_plate_features=settings.enable_plate_features,
        vehicle_model_configured=bool(veh_status["vehicle_model_configured"]),
        vehicle_model_path=str(veh_status["vehicle_model_path"]),
        vehicle_classes=list(veh_status["vehicle_classes"]),
        plate_model_configured=bool(plt_status["plate_model_configured"]),
        plate_model_path=str(plt_status["plate_model_path"]),
        ocr_available=bool(ocr_info["available"]),
        ocr_status=str(ocr_info["status"]),
    )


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
    camera_id: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    current_admin: Admin = Depends(get_current_admin),
) -> LiveDetectionResponse:
    return await process_live_frame(
        file,
        db,
        admin_id=current_admin.id,
        session_id=session_id,
        camera_id=camera_id,
    )


@router.post("/live/reset", response_model=LiveSessionResetResponse)
def reset_live(
    payload: LiveSessionResetRequest,
    current_admin: Admin = Depends(get_current_admin),
) -> LiveSessionResetResponse:
    cleared = reset_live_session(admin_id=current_admin.id, session_id=payload.session_id)
    return LiveSessionResetResponse(session_id=payload.session_id, cleared=cleared)


@router.get("/events", response_model=PaginatedEventsResponse)
def get_detection_events(
    detection_id: Optional[int] = Query(default=None, ge=1),
    detection_class: Optional[str] = Query(default=None),
    camera_id: Optional[str] = Query(default=None, max_length=64),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PaginatedEventsResponse:
    return list_detection_events(
        db,
        detection_id=detection_id,
        detection_class=detection_class,
        camera_id=camera_id,
        page=page,
        page_size=page_size,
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


@router.post("/history/bulk-delete", response_model=BulkDeleteResponse)
def bulk_delete_history(
    payload: BulkDeleteRequest,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> BulkDeleteResponse:
    deleted = bulk_delete_detection_records(db, payload.ids)
    return BulkDeleteResponse(
        message=f"Deleted {deleted} detection record(s).",
        deleted_count=deleted,
    )


@router.delete("/history", response_model=BulkDeleteResponse)
def clear_history(
    detection_type: Optional[str] = Query(default=None),
    violation_status: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> BulkDeleteResponse:
    deleted = delete_filtered_detection_records(
        db,
        detection_type=detection_type,
        violation_status=violation_status,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    return BulkDeleteResponse(
        message=f"Deleted {deleted} detection record(s).",
        deleted_count=deleted,
    )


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
