"""Reports, analytics, and CSV export routes."""

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.report import PeriodReportResponse, ReportSummaryResponse
from app.services.report_service import generate_csv_report, get_period_report, get_report_summary

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.get("/summary", response_model=ReportSummaryResponse)
def reports_summary(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    detection_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> ReportSummaryResponse:
    return get_report_summary(
        db,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        detection_type=detection_type,
    )


@router.get("/daily", response_model=PeriodReportResponse)
def reports_daily(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    detection_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PeriodReportResponse:
    return get_period_report(
        db,
        "daily",
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        detection_type=detection_type,
    )


@router.get("/weekly", response_model=PeriodReportResponse)
def reports_weekly(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    detection_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PeriodReportResponse:
    return get_period_report(
        db,
        "weekly",
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        detection_type=detection_type,
    )


@router.get("/monthly", response_model=PeriodReportResponse)
def reports_monthly(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    detection_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PeriodReportResponse:
    return get_period_report(
        db,
        "monthly",
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        detection_type=detection_type,
    )


@router.get("/export")
def export_report_csv(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    detection_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> Response:
    csv_text = generate_csv_report(
        db,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        detection_type=detection_type,
    )
    date_part = f"{start_date or 'all'}_to_{end_date or 'all'}"
    filename = f"safety_helmet_report_{date_part}.csv"
    return Response(
        content=csv_text.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
