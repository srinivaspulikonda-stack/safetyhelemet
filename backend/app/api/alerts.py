"""Safety alerts management, export, and deletion routes."""

from datetime import date
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.alert import AlertItemResponse, PaginatedAlertsResponse, UpdateAlertStatusRequest
from app.schemas.detection import BulkDeleteResponse, DeleteRecordResponse
from app.services.alert_service import (
    delete_alert,
    delete_filtered_alerts,
    export_alerts_csv,
    export_alerts_json,
    list_alerts,
    update_alert_status,
)

router = APIRouter(prefix="/alerts", tags=["Safety Alerts"])


@router.get("", response_model=PaginatedAlertsResponse)
def get_alerts(
    alert_status: Optional[str] = Query(default=None, alias="status"),
    detection_type: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PaginatedAlertsResponse:
    return list_alerts(
        db,
        status_filter=alert_status,
        detection_type=detection_type,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        page=page,
        page_size=page_size,
    )


@router.get("/export")
def export_alerts(
    format: Literal["csv", "json"] = Query(default="csv"),
    alert_status: Optional[str] = Query(default=None, alias="status"),
    detection_type: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> Response:
    kwargs = dict(
        status_filter=alert_status,
        detection_type=detection_type,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    if format == "json":
        body = export_alerts_json(db, **kwargs)
        return Response(
            content=body.encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="safety_alerts.json"'},
        )
    body = export_alerts_csv(db, **kwargs)
    return Response(
        content=body.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="safety_alerts.csv"'},
    )


@router.delete("", response_model=BulkDeleteResponse)
def clear_alerts(
    alert_status: Optional[str] = Query(default=None, alias="status"),
    detection_type: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> BulkDeleteResponse:
    deleted = delete_filtered_alerts(
        db,
        status_filter=alert_status,
        detection_type=detection_type,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    return BulkDeleteResponse(
        message=f"Deleted {deleted} safety alert(s).",
        deleted_count=deleted,
    )


@router.patch("/{alert_id}/status", response_model=AlertItemResponse)
def patch_alert_status(
    alert_id: int,
    payload: UpdateAlertStatusRequest,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> AlertItemResponse:
    return update_alert_status(db, alert_id, payload.alert_status)


@router.delete("/{alert_id}", response_model=DeleteRecordResponse)
def remove_alert(
    alert_id: int,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> DeleteRecordResponse:
    delete_alert(db, alert_id)
    return DeleteRecordResponse(
        message="Safety alert deleted successfully.",
        deleted_id=alert_id,
    )
