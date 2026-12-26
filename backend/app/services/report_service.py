"""Analytics reports (summary, daily, weekly, monthly) and CSV export."""

from collections import defaultdict
import csv
from datetime import datetime, timedelta
import io
import json
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.constants import AlertStatus, DetectionType
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.schemas.report import PeriodReportPoint, PeriodReportResponse, ReportSummaryResponse
from app.services.detector import calculate_compliance


def _sanitize_csv_cell(value: object) -> str:
    """Neutralize CSV formula injection in spreadsheet tools."""
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def _apply_date_filters(query, column, start_date: Optional[str], end_date: Optional[str]):
    if start_date:
        query = query.where(column >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.where(column < datetime.fromisoformat(end_date) + timedelta(days=1))
    return query


def _fetch_records(
    db: Session,
    start_date: Optional[str],
    end_date: Optional[str],
    detection_type: Optional[str] = None,
) -> List[DetectionRecord]:
    query = select(DetectionRecord)
    query = _apply_date_filters(query, DetectionRecord.created_at, start_date, end_date)
    if detection_type and detection_type != "All":
        query = query.where(DetectionRecord.detection_type == detection_type)
    return db.execute(query.order_by(DetectionRecord.created_at.asc(), DetectionRecord.id.asc())).scalars().all()


def get_report_summary(
    db: Session,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    detection_type: Optional[str] = None,
) -> ReportSummaryResponse:
    records = _fetch_records(db, start_date, end_date, detection_type)

    total_detections = len(records)
    total_workers = sum(r.total_workers for r in records)
    total_helmets = sum(r.helmet_count for r in records)
    total_no_helmets = sum(r.no_helmet_count for r in records)
    total_uncertain = sum(int(getattr(r, "uncertain_count", 0) or 0) for r in records)
    total_violations = sum(1 for r in records if r.no_helmet_count > 0)

    image_count = sum(1 for r in records if r.detection_type == DetectionType.IMAGE.value)
    video_count = sum(1 for r in records if r.detection_type == DetectionType.VIDEO.value)
    live_count = sum(1 for r in records if r.detection_type == DetectionType.LIVE_CAMERA.value)

    alert_query = select(SafetyAlert)
    alert_query = _apply_date_filters(alert_query, SafetyAlert.created_at, start_date, end_date)
    if detection_type and detection_type != "All":
        alert_query = alert_query.join(DetectionRecord).where(
            DetectionRecord.detection_type == detection_type
        )
    alerts = db.execute(alert_query).scalars().all()

    pending = sum(1 for a in alerts if a.alert_status == AlertStatus.PENDING.value)
    reviewed = sum(1 for a in alerts if a.alert_status == AlertStatus.REVIEWED.value)
    resolved = sum(1 for a in alerts if a.alert_status == AlertStatus.RESOLVED.value)

    return ReportSummaryResponse(
        start_date=start_date,
        end_date=end_date,
        total_detections=total_detections,
        total_workers=total_workers,
        total_helmet_detections=total_helmets,
        total_no_helmet_detections=total_no_helmets,
        total_uncertain_detections=total_uncertain,
        total_violations=total_violations,
        safety_compliance_percentage=calculate_compliance(total_helmets, total_workers),
        image_detections=image_count,
        video_detections=video_count,
        live_detections=live_count,
        pending_alerts=pending,
        reviewed_alerts=reviewed,
        resolved_alerts=resolved,
    )


def _aggregate_by_period(
    records: List[DetectionRecord],
    granularity: str,
    start_date: Optional[str],
    end_date: Optional[str],
) -> PeriodReportResponse:
    buckets: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"detections": 0, "workers": 0, "helmets": 0, "no_helmets": 0, "uncertain": 0, "violations": 0}
    )
    labels: Dict[str, str] = {}

    for rec in records:
        dt = rec.created_at.date()
        if granularity == "daily":
            key = dt.isoformat()
            label = dt.strftime("%b %d, %Y")
        elif granularity == "weekly":
            iso_year, iso_week, _ = dt.isocalendar()
            key = f"{iso_year}-W{iso_week:02d}"
            monday = dt - timedelta(days=dt.weekday())
            label = f"Week {iso_week} ({monday.strftime('%b %d')})"
        else:
            key = dt.strftime("%Y-%m")
            label = dt.strftime("%b %Y")

        labels[key] = label
        b = buckets[key]
        b["detections"] += 1
        b["workers"] += int(rec.total_workers)
        b["helmets"] += int(rec.helmet_count)
        b["no_helmets"] += int(rec.no_helmet_count)
        b["uncertain"] += int(getattr(rec, "uncertain_count", 0) or 0)
        if rec.no_helmet_count > 0:
            b["violations"] += 1

    items = [
        PeriodReportPoint(
            period=key,
            label=labels[key],
            detections=data["detections"],
            total_workers=data["workers"],
            helmet_count=data["helmets"],
            no_helmet_count=data["no_helmets"],
            uncertain_count=data["uncertain"],
            violations=data["violations"],
            compliance_percentage=calculate_compliance(data["helmets"], data["workers"]),
        )
        for key, data in sorted(buckets.items())
    ]

    return PeriodReportResponse(
        granularity=granularity,
        start_date=start_date,
        end_date=end_date,
        items=items,
    )


def get_period_report(
    db: Session,
    granularity: str,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    detection_type: Optional[str] = None,
) -> PeriodReportResponse:
    records = _fetch_records(db, start_date, end_date, detection_type)
    return _aggregate_by_period(records, granularity, start_date, end_date)


def generate_csv_report(
    db: Session,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    detection_type: Optional[str] = None,
) -> str:
    records = _fetch_records(db, start_date, end_date, detection_type)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Detection ID",
        "Date",
        "Time (UTC)",
        "Source",
        "Total Workers",
        "Helmet Count",
        "No-Helmet Count",
        "Uncertain Count",
        "Compliance (%)",
        "Violation Status",
    ])
    for rec in records:
        writer.writerow([
            rec.id,
            rec.created_at.strftime("%Y-%m-%d"),
            rec.created_at.strftime("%H:%M:%S"),
            _sanitize_csv_cell(rec.detection_type),
            rec.total_workers,
            rec.helmet_count,
            rec.no_helmet_count,
            int(getattr(rec, "uncertain_count", 0) or 0),
            f"{float(rec.compliance_percentage):.2f}",
            _sanitize_csv_cell(rec.violation_status),
        ])
    return output.getvalue()


def generate_json_report(
    db: Session,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    detection_type: Optional[str] = None,
) -> str:
    records = _fetch_records(db, start_date, end_date, detection_type)
    summary = get_report_summary(
        db,
        start_date=start_date,
        end_date=end_date,
        detection_type=detection_type,
    )
    payload = {
        "summary": summary.model_dump(mode="json"),
        "records": [
            {
                "id": rec.id,
                "date": rec.created_at.strftime("%Y-%m-%d"),
                "time_utc": rec.created_at.strftime("%H:%M:%S"),
                "detection_type": rec.detection_type,
                "total_workers": rec.total_workers,
                "helmet_count": rec.helmet_count,
                "no_helmet_count": rec.no_helmet_count,
                "uncertain_count": int(getattr(rec, "uncertain_count", 0) or 0),
                "compliance_percentage": float(rec.compliance_percentage),
                "violation_status": rec.violation_status,
                "created_at": rec.created_at.isoformat(),
            }
            for rec in records
        ],
    }
    return json.dumps(payload, indent=2)
