"""Safety alerts management routes."""

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.alert import AlertItemResponse, PaginatedAlertsResponse, UpdateAlertStatusRequest
from app.services.alert_service import list_alerts, update_alert_status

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


@router.patch("/{alert_id}/status", response_model=AlertItemResponse)
def patch_alert_status(
    alert_id: int,
    payload: UpdateAlertStatusRequest,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> AlertItemResponse:
    return update_alert_status(db, alert_id, payload.alert_status)
