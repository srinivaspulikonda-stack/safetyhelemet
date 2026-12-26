"""Safety alert generation, cooldown tracking, filtering, and status updates."""

from datetime import datetime, timedelta
import csv
import io
import json
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.core.constants import ALERT_MESSAGE, AlertStatus
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.schemas.alert import AlertItemResponse, PaginatedAlertsResponse
from app.services.storage import db_path_to_api_url, safe_delete_db_file


class LiveCooldownTracker:
    """Prevents flooding duplicate alerts and records during live webcam streaming.

    Supports both:
    - Per-worker `(session_key, track_id)` deduplication so Worker #2 without a helmet is
      not suppressed by Worker #1's cooldown while Worker #1 does not re-alert every frame.
    - Session-level record interval throttling so PostgreSQL is never flooded with frames.
    """

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, float]] = {}
        self._track_alerts: Dict[str, float] = {}
        self._ttl_seconds = ttl_seconds

    def _prune_locked(self, now: float) -> None:
        stale = [
            key
            for key, state in self._sessions.items()
            if now - state.get("last_seen", 0.0) > self._ttl_seconds
        ]
        for key in stale:
            del self._sessions[key]
        stale_tracks = [
            tkey
            for tkey, ts in self._track_alerts.items()
            if now - ts > self._ttl_seconds
        ]
        for tkey in stale_tracks:
            del self._track_alerts[tkey]

    def evaluate(
        self,
        session_key: str,
        *,
        has_violation: bool,
        has_detections: bool,
        alert_cooldown_seconds: float,
        record_interval_seconds: float,
        violating_track_ids: Optional[List[int]] = None,
    ) -> Tuple[bool, bool, bool, int]:
        """Determine whether to persist a record and/or alert for this frame.

        Returns:
            (should_save_record, should_create_alert, cooldown_active, cooldown_remaining_seconds)
        """
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            state = self._sessions.setdefault(
                session_key,
                {
                    "last_seen": now,
                    "last_alert": 0.0,
                    "last_record": 0.0,
                    "has_recorded_detection": 0.0,
                },
            )
            state["last_seen"] = now

            last_alert = state["last_alert"]
            elapsed_alert = (now - last_alert) if last_alert > 0 else float("inf")
            session_cooldown_active = elapsed_alert < alert_cooldown_seconds
            session_remaining = (
                max(0, int(math.ceil(alert_cooldown_seconds - elapsed_alert)))
                if session_cooldown_active
                else 0
            )

            # Per-worker cooldown evaluation when track IDs are provided
            if has_violation and violating_track_ids is not None and len(violating_track_ids) > 0:
                new_alert_tracks: List[int] = []
                min_track_remaining: Optional[int] = None
                for tid in violating_track_ids:
                    tkey = f"{session_key}:t{tid}"
                    t_last = self._track_alerts.get(tkey, 0.0)
                    t_elapsed = (now - t_last) if t_last > 0 else float("inf")
                    if t_elapsed >= alert_cooldown_seconds:
                        new_alert_tracks.append(tid)
                    else:
                        rem = max(0, int(math.ceil(alert_cooldown_seconds - t_elapsed)))
                        min_track_remaining = rem if min_track_remaining is None else min(min_track_remaining, rem)

                if new_alert_tracks:
                    for tid in new_alert_tracks:
                        self._track_alerts[f"{session_key}:t{tid}"] = now
                    state["last_alert"] = now
                    state["last_record"] = now
                    state["has_recorded_detection"] = 1.0
                    return True, True, False, 0

                cooldown_active = True
                remaining = min_track_remaining if min_track_remaining is not None else session_remaining
                if has_detections:
                    elapsed_record = (now - state["last_record"]) if state["last_record"] > 0 else float("inf")
                    if state["has_recorded_detection"] == 0.0 or elapsed_record >= record_interval_seconds:
                        state["last_record"] = now
                        state["has_recorded_detection"] = 1.0
                        return True, False, cooldown_active, remaining
                return False, False, cooldown_active, remaining

            if has_violation and not session_cooldown_active:
                state["last_alert"] = now
                state["last_record"] = now
                state["has_recorded_detection"] = 1.0
                return True, True, False, 0

            if has_detections:
                elapsed_record = (now - state["last_record"]) if state["last_record"] > 0 else float("inf")
                if state["has_recorded_detection"] == 0.0 or elapsed_record >= record_interval_seconds:
                    state["last_record"] = now
                    state["has_recorded_detection"] = 1.0
                    return True, False, has_violation and session_cooldown_active, session_remaining

            return False, False, has_violation and session_cooldown_active, session_remaining

    def clear_session(self, session_key: str) -> None:
        prefix = f"{session_key}:t"
        with self._lock:
            self._sessions.pop(session_key, None)
            for tkey in [k for k in self._track_alerts if k.startswith(prefix)]:
                del self._track_alerts[tkey]

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._track_alerts.clear()


live_cooldown_tracker = LiveCooldownTracker()


def create_safety_alert(
    db: Session,
    *,
    detection_id: int,
    captured_image_path: Optional[str],
    alert_message: str = ALERT_MESSAGE,
    created_at: Optional[datetime] = None,
) -> SafetyAlert:
    """Persist a new safety alert tied to a detection record."""
    alert = SafetyAlert(
        detection_id=detection_id,
        alert_message=alert_message,
        alert_status=AlertStatus.PENDING.value,
        captured_image_path=captured_image_path,
    )
    if created_at is not None:
        alert.created_at = created_at
    db.add(alert)
    db.flush()
    return alert


def serialize_alert_item(alert: SafetyAlert) -> AlertItemResponse:
    det = alert.detection
    return AlertItemResponse(
        id=alert.id,
        detection_id=alert.detection_id,
        detection_type=det.detection_type if det else "Unknown",
        violation_type="No Helmet Detected",
        alert_message=alert.alert_message,
        alert_status=alert.alert_status,
        captured_image_url=db_path_to_api_url(alert.captured_image_path),
        captured_image_path=alert.captured_image_path,
        helmet_count=det.helmet_count if det else 0,
        no_helmet_count=det.no_helmet_count if det else 0,
        total_workers=det.total_workers if det else 0,
        compliance_percentage=float(det.compliance_percentage) if det else 0.0,
        created_at=alert.created_at,
    )


def list_alerts(
    db: Session,
    *,
    status_filter: Optional[str] = None,
    detection_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
) -> PaginatedAlertsResponse:
    """Query paginated safety alerts with summary status counters."""
    query = select(SafetyAlert).join(DetectionRecord).options(joinedload(SafetyAlert.detection))
    count_query = select(func.count(SafetyAlert.id)).join(DetectionRecord)

    filters = []
    if status_filter and status_filter != "All":
        filters.append(SafetyAlert.alert_status == status_filter)
    if detection_type and detection_type != "All":
        filters.append(DetectionRecord.detection_type == detection_type)
    if start_date:
        start_dt = datetime.fromisoformat(start_date)
        filters.append(SafetyAlert.created_at >= start_dt)
    if end_date:
        end_dt = datetime.fromisoformat(end_date) + timedelta(days=1)
        filters.append(SafetyAlert.created_at < end_dt)

    for cond in filters:
        query = query.where(cond)
        count_query = count_query.where(cond)

    total = int(db.execute(count_query).scalar() or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size

    rows = db.execute(
        query.order_by(SafetyAlert.created_at.desc(), SafetyAlert.id.desc())
        .offset(offset)
        .limit(page_size)
    ).scalars().all()

    status_counts_rows = db.execute(
        select(SafetyAlert.alert_status, func.count(SafetyAlert.id)).group_by(SafetyAlert.alert_status)
    ).all()
    counts_map = {row[0]: int(row[1]) for row in status_counts_rows}

    return PaginatedAlertsResponse(
        items=[serialize_alert_item(row) for row in rows],
        total=total,
        pending_count=counts_map.get(AlertStatus.PENDING.value, 0),
        reviewed_count=counts_map.get(AlertStatus.REVIEWED.value, 0),
        resolved_count=counts_map.get(AlertStatus.RESOLVED.value, 0),
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def update_alert_status(db: Session, alert_id: int, new_status: AlertStatus) -> AlertItemResponse:
    """Transition a safety alert to Pending, Reviewed, or Resolved."""
    alert = db.execute(
        select(SafetyAlert)
        .options(joinedload(SafetyAlert.detection))
        .where(SafetyAlert.id == alert_id)
    ).scalar_one_or_none()
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Safety alert not found.")

    alert.alert_status = new_status.value
    db.commit()
    db.refresh(alert)
    return serialize_alert_item(alert)


def _sanitize_csv_value(value: object) -> str:
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def _cleanup_orphan_alert_image(db: Session, image_path: Optional[str]) -> None:
    """Delete an alert snapshot only if no detection record or other alert still references it."""
    if not image_path:
        return
    ref_in_records = db.execute(
        select(func.count(DetectionRecord.id)).where(DetectionRecord.processed_file_path == image_path)
    ).scalar() or 0
    ref_in_alerts = db.execute(
        select(func.count(SafetyAlert.id)).where(SafetyAlert.captured_image_path == image_path)
    ).scalar() or 0
    if int(ref_in_records) == 0 and int(ref_in_alerts) == 0:
        safe_delete_db_file(image_path)


def delete_alert(db: Session, alert_id: int) -> None:
    alert = db.get(SafetyAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Safety alert not found.")
    image_path = alert.captured_image_path
    db.delete(alert)
    db.commit()
    _cleanup_orphan_alert_image(db, image_path)


def delete_filtered_alerts(
    db: Session,
    *,
    status_filter: Optional[str] = None,
    detection_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> int:
    query = select(SafetyAlert).join(DetectionRecord)
    if status_filter and status_filter != "All":
        query = query.where(SafetyAlert.alert_status == status_filter)
    if detection_type and detection_type != "All":
        query = query.where(DetectionRecord.detection_type == detection_type)
    if start_date:
        query = query.where(SafetyAlert.created_at >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.where(SafetyAlert.created_at < datetime.fromisoformat(end_date) + timedelta(days=1))

    alerts = db.execute(query).scalars().all()
    if not alerts:
        return 0
    image_paths = {a.captured_image_path for a in alerts if a.captured_image_path}
    for alert in alerts:
        db.delete(alert)
    count = len(alerts)
    db.commit()
    for path in image_paths:
        _cleanup_orphan_alert_image(db, path)
    return count


def _fetch_filtered_alerts(
    db: Session,
    *,
    status_filter: Optional[str] = None,
    detection_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> List[SafetyAlert]:
    query = select(SafetyAlert).join(DetectionRecord).options(joinedload(SafetyAlert.detection))
    if status_filter and status_filter != "All":
        query = query.where(SafetyAlert.alert_status == status_filter)
    if detection_type and detection_type != "All":
        query = query.where(DetectionRecord.detection_type == detection_type)
    if start_date:
        query = query.where(SafetyAlert.created_at >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.where(SafetyAlert.created_at < datetime.fromisoformat(end_date) + timedelta(days=1))
    return db.execute(query.order_by(SafetyAlert.created_at.desc(), SafetyAlert.id.desc())).scalars().all()


def export_alerts_csv(
    db: Session,
    *,
    status_filter: Optional[str] = None,
    detection_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    alerts = _fetch_filtered_alerts(
        db,
        status_filter=status_filter,
        detection_type=detection_type,
        start_date=start_date,
        end_date=end_date,
    )
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "Alert ID",
        "Detection ID",
        "Date",
        "Time (UTC)",
        "Source",
        "Violation Type",
        "Alert Message",
        "Status",
        "Total Workers",
        "Helmet Count",
        "No-Helmet Count",
        "Compliance (%)",
    ])
    for alert in alerts:
        det = alert.detection
        writer.writerow([
            alert.id,
            alert.detection_id,
            alert.created_at.strftime("%Y-%m-%d"),
            alert.created_at.strftime("%H:%M:%S"),
            _sanitize_csv_value(det.detection_type if det else "Unknown"),
            "No Helmet Detected",
            _sanitize_csv_value(alert.alert_message),
            _sanitize_csv_value(alert.alert_status),
            det.total_workers if det else 0,
            det.helmet_count if det else 0,
            det.no_helmet_count if det else 0,
            f"{float(det.compliance_percentage):.2f}" if det else "0.00",
        ])
    return out.getvalue()


def export_alerts_json(
    db: Session,
    *,
    status_filter: Optional[str] = None,
    detection_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    alerts = _fetch_filtered_alerts(
        db,
        status_filter=status_filter,
        detection_type=detection_type,
        start_date=start_date,
        end_date=end_date,
    )
    payload = [serialize_alert_item(a).model_dump(mode="json") for a in alerts]
    return json.dumps(payload, indent=2)
