"""Admin dashboard statistics and recent activity routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.dashboard import DashboardStatisticsResponse, RecentActivityResponse
from app.services.dashboard_service import get_dashboard_statistics, get_recent_activity

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/statistics", response_model=DashboardStatisticsResponse)
def dashboard_statistics(
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> DashboardStatisticsResponse:
    return get_dashboard_statistics(db)


@router.get("/recent-activity", response_model=RecentActivityResponse)
def dashboard_recent_activity(
    limit: int = Query(default=8, ge=1, le=50),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> RecentActivityResponse:
    return get_recent_activity(db, limit=limit)
