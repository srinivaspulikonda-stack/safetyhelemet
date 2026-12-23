"""Safety alert generation, cooldown tracking, filtering, and status updates."""

from datetime import datetime, timedelta
import math
import threading
import time
from typing import Dict, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.core.constants import ALERT_MESSAGE, AlertStatus
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.schemas.alert import AlertItemResponse, PaginatedAlertsResponse
from app.services.storage import db_path_to_api_url


class LiveCooldownTracker:
    """Prevents flooding duplicate alerts and records during live webcam streaming."""

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, float]] = {}
        self._ttl_seconds = ttl_seconds

    def _prune_locked(self, now: float) -> None:
        stale = [
            key
            for key, state in self._sessions.items()
            if now - state.get("last_seen", 0.0) > self._ttl_seconds
        ]
        for key in stale:
            del self._sessions[key]

    def evaluate(
        self,
        session_key: str,
        *,
        has_violation: bool,
        has_detections: bool,
        alert_cooldown_seconds: float,
        record_interval_seconds: float,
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
            cooldown_active = elapsed_alert < alert_cooldown_seconds
            remaining = max(0, int(math.ceil(alert_cooldown_seconds - elapsed_alert))) if cooldown_active else 0

            if has_violation and not cooldown_active:
                state["last_alert"] = now
                state["last_record"] = now
                state["has_recorded_detection"] = 1.0
                return True, True, False, 0

            if has_detections:
                elapsed_record = (now - state["last_record"]) if state["last_record"] > 0 else float("inf")
                if state["has_recorded_detection"] == 0.0 or elapsed_record >= record_interval_seconds:
                    state["last_record"] = now
                    state["has_recorded_detection"] = 1.0
                    return True, False, has_violation and cooldown_active, remaining

            return False, False, has_violation and cooldown_active, remaining

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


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
