"""Dashboard statistics and recent activity aggregations from actual database records."""

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.core.constants import AlertStatus
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.schemas.dashboard import (
    DailyViolationPoint,
    DashboardStatisticsResponse,
    RecentActivityResponse,
    RecentAlertItem,
    RecentDetectionItem,
    WeeklyStatPoint,
)
from app.services.detector import calculate_compliance
from app.services.storage import db_path_to_api_url


def _today_utc() -> date:
    return datetime.now(timezone.utc).date()


def get_dashboard_statistics(db: Session) -> DashboardStatisticsResponse:
    agg = db.execute(
        select(
            func.count(DetectionRecord.id),
            func.coalesce(func.sum(DetectionRecord.total_workers), 0),
            func.coalesce(func.sum(DetectionRecord.helmet_count), 0),
            func.coalesce(func.sum(DetectionRecord.no_helmet_count), 0),
            func.coalesce(func.sum(DetectionRecord.uncertain_count), 0),
        )
    ).one()

    total_detections = int(agg[0] or 0)
    total_workers = int(agg[1] or 0)
    total_helmets = int(agg[2] or 0)
    total_no_helmets = int(agg[3] or 0)
    total_uncertain = int(agg[4] or 0)

    total_violations = int(
        db.execute(
            select(func.count(DetectionRecord.id)).where(DetectionRecord.no_helmet_count > 0)
        ).scalar()
        or 0
    )
    pending_alerts = int(
        db.execute(
            select(func.count(SafetyAlert.id)).where(SafetyAlert.alert_status == AlertStatus.PENDING.value)
        ).scalar()
        or 0
    )

    today = _today_utc()

    # Daily violations & detections over the last 7 days (portable across MySQL and SQLite)
    daily_start = today - timedelta(days=6)
    daily_records = db.execute(
        select(DetectionRecord).where(
            DetectionRecord.created_at >= datetime.combine(daily_start, datetime.min.time())
        )
    ).scalars().all()

    daily_map: Dict[date, Dict[str, int]] = defaultdict(
        lambda: {"helmet": 0, "no_helmet": 0, "uncertain": 0, "total_workers": 0, "violations": 0}
    )
    for rec in daily_records:
        bucket = rec.created_at.date()
        daily_map[bucket]["helmet"] += int(rec.helmet_count)
        daily_map[bucket]["no_helmet"] += int(rec.no_helmet_count)
        daily_map[bucket]["uncertain"] += int(getattr(rec, "uncertain_count", 0) or 0)
        daily_map[bucket]["total_workers"] += int(rec.total_workers)
        if rec.no_helmet_count > 0:
            daily_map[bucket]["violations"] += 1

    daily_violations: List[DailyViolationPoint] = []
    for offset in range(7):
        day = daily_start + timedelta(days=offset)
        stats = daily_map[day]
        daily_violations.append(
            DailyViolationPoint(
                date=day.isoformat(),
                helmet_count=stats["helmet"],
                no_helmet_count=stats["no_helmet"],
                uncertain_count=stats["uncertain"],
                total_workers=stats["total_workers"],
                violations=stats["violations"],
            )
        )

    # Weekly detection statistics over the last 4 rolling 7-day windows
    four_weeks_start = today - timedelta(days=27)
    weekly_records = db.execute(
        select(DetectionRecord).where(
            DetectionRecord.created_at >= datetime.combine(four_weeks_start, datetime.min.time())
        )
    ).scalars().all()

    weekly_statistics: List[WeeklyStatPoint] = []
    for w_idx in range(4):
        w_start = four_weeks_start + timedelta(days=w_idx * 7)
        w_end = w_start + timedelta(days=6)
        w_detections = 0
        w_helmets = 0
        w_no_helmets = 0
        w_uncertain = 0
        w_workers = 0
        for rec in weekly_records:
            d = rec.created_at.date()
            if w_start <= d <= w_end:
                w_detections += 1
                w_helmets += int(rec.helmet_count)
                w_no_helmets += int(rec.no_helmet_count)
                w_uncertain += int(getattr(rec, "uncertain_count", 0) or 0)
                w_workers += int(rec.total_workers)
        weekly_statistics.append(
            WeeklyStatPoint(
                week_label=f"{w_start.strftime('%b %d')} - {w_end.strftime('%b %d')}",
                start_date=w_start.isoformat(),
                end_date=w_end.isoformat(),
                detections=w_detections,
                helmet_count=w_helmets,
                no_helmet_count=w_no_helmets,
                uncertain_count=w_uncertain,
                total_workers=w_workers,
                compliance_percentage=calculate_compliance(w_helmets, w_workers),
            )
        )

    return DashboardStatisticsResponse(
        total_detections=total_detections,
        total_workers_detected=total_workers,
        total_helmet_detections=total_helmets,
        total_no_helmet_detections=total_no_helmets,
        total_uncertain_detections=total_uncertain,
        total_safety_violations=total_violations,
        pending_alerts_count=pending_alerts,
        safety_compliance_percentage=calculate_compliance(total_helmets, total_workers),
        daily_violations=daily_violations,
        weekly_statistics=weekly_statistics,
    )


def get_recent_activity(db: Session, limit: int = 8) -> RecentActivityResponse:
    detections = db.execute(
        select(DetectionRecord)
        .order_by(DetectionRecord.created_at.desc(), DetectionRecord.id.desc())
        .limit(limit)
    ).scalars().all()

    alerts = db.execute(
        select(SafetyAlert)
        .options(joinedload(SafetyAlert.detection))
        .order_by(SafetyAlert.created_at.desc(), SafetyAlert.id.desc())
        .limit(limit)
    ).scalars().all()

    return RecentActivityResponse(
        recent_detections=[
            RecentDetectionItem(
                id=d.id,
                detection_type=d.detection_type,
                total_workers=d.total_workers,
                helmet_count=d.helmet_count,
                no_helmet_count=d.no_helmet_count,
                uncertain_count=int(getattr(d, "uncertain_count", 0) or 0),
                compliance_percentage=float(d.compliance_percentage),
                violation_status=d.violation_status,
                processed_image_url=(
                    db_path_to_api_url(d.processed_file_path)
                    if d.detection_type != "Video"
                    else None
                ),
                created_at=d.created_at,
            )
            for d in detections
        ],
        recent_alerts=[
            RecentAlertItem(
                id=a.id,
                detection_id=a.detection_id,
                alert_message=a.alert_message,
                alert_status=a.alert_status,
                detection_type=a.detection.detection_type if a.detection else "Unknown",
                captured_image_url=db_path_to_api_url(a.captured_image_path),
                created_at=a.created_at,
            )
            for a in alerts
        ],
    )
