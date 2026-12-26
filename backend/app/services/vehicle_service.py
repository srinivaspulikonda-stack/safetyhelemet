"""Bike number plate capture persistence, fine filing, cooldown tracking, delete, and export."""

import csv
from datetime import datetime, timedelta
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Dict, Optional

import cv2
from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.vehicle import VehicleCapture
from app.schemas.vehicle import (
    PaginatedVehiclesResponse,
    UpdatePlateFineRequest,
    VehicleCaptureResponse,
)
from app.services.detector import ExtractedPlateEvidence
from app.services.storage import db_path_to_api_url, new_processed_path, safe_delete_db_file


class VehicleCooldownTracker:
    """Prevents spamming duplicate plate images on consecutive live frames."""

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._lock = threading.Lock()
        self._last_capture: Dict[str, float] = {}
        self._ttl = ttl_seconds

    def should_capture(self, key: str, cooldown_seconds: float, force: bool = False) -> bool:
        now = time.monotonic()
        with self._lock:
            stale = [k for k, ts in self._last_capture.items() if now - ts > self._ttl]
            for k in stale:
                del self._last_capture[k]

            last = self._last_capture.get(key, 0.0)
            elapsed = (now - last) if last > 0 else float("inf")
            if force or elapsed >= cooldown_seconds:
                self._last_capture[key] = now
                return True
            return False

    def clear(self) -> None:
        with self._lock:
            self._last_capture.clear()


vehicle_cooldown_tracker = VehicleCooldownTracker()


def serialize_vehicle(item: VehicleCapture) -> VehicleCaptureResponse:
    return VehicleCaptureResponse(
        id=item.id,
        detection_id=item.detection_id,
        alert_id=item.alert_id,
        source_type=item.source_type,
        vehicle_type=item.vehicle_type,
        confidence=float(item.confidence),
        plate_number=item.plate_number or None,
        plate_crop_source=item.plate_crop_source or None,
        fine_status=item.fine_status or "Pending Review",
        fine_notes=item.fine_notes or None,
        captured_image_url=db_path_to_api_url(item.captured_image_path),
        cropped_image_url=db_path_to_api_url(item.cropped_image_path),
        cropped_filename=Path(item.cropped_image_path).name if item.cropped_image_path else None,
        captured_filename=Path(item.captured_image_path).name if item.captured_image_path else None,
        created_at=item.created_at,
    )


def save_plate_evidence(
    db: Session,
    *,
    evidence: ExtractedPlateEvidence,
    source_type: str,
    full_frame_rel_path: Optional[str],
    detection_id: Optional[int] = None,
    alert_id: Optional[int] = None,
) -> VehicleCapture:
    """Persist an enhanced bike license plate crop + OCR number for fine filing."""
    crop_rel: Optional[str] = None
    if evidence.crop_bgr is not None and evidence.crop_bgr.size > 0:
        crop_abs, crop_rel_path = new_processed_path("plate_crop", ".jpg")
        if cv2.imwrite(str(crop_abs), evidence.crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            crop_rel = crop_rel_path

    clean_plate = re.sub(r"[^A-Z0-9]", "", (evidence.plate_number or "").upper())[:32] or None

    record = VehicleCapture(
        detection_id=detection_id,
        alert_id=alert_id,
        source_type=source_type,
        vehicle_type="Motorcycle",
        confidence=round(float(evidence.confidence) * 100.0, 2),
        plate_number=clean_plate,
        plate_crop_source=evidence.crop_source,
        fine_status="Pending Review",
        fine_notes=None,
        captured_image_path=full_frame_rel_path,
        cropped_image_path=crop_rel,
    )
    db.add(record)
    db.flush()
    return record


def _apply_filters(
    query,
    *,
    vehicle_type: Optional[str],
    source_type: Optional[str],
    fine_status: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
):
    if vehicle_type and vehicle_type != "All":
        query = query.where(VehicleCapture.vehicle_type == vehicle_type)
    if source_type and source_type != "All":
        query = query.where(VehicleCapture.source_type == source_type)
    if fine_status and fine_status != "All":
        query = query.where(VehicleCapture.fine_status == fine_status)
    if start_date:
        query = query.where(VehicleCapture.created_at >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.where(VehicleCapture.created_at < datetime.fromisoformat(end_date) + timedelta(days=1))
    return query


def list_vehicle_captures(
    db: Session,
    *,
    vehicle_type: Optional[str] = None,
    source_type: Optional[str] = None,
    fine_status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
) -> PaginatedVehiclesResponse:
    query = _apply_filters(
        select(VehicleCapture),
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date,
        end_date=end_date,
    )
    count_query = _apply_filters(
        select(func.count(VehicleCapture.id)),
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date,
        end_date=end_date,
    )

    total = int(db.execute(count_query).scalar() or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size

    rows = db.execute(
        query.order_by(VehicleCapture.created_at.desc(), VehicleCapture.id.desc())
        .offset(offset)
        .limit(page_size)
    ).scalars().all()

    type_rows = db.execute(
        select(VehicleCapture.vehicle_type, func.count(VehicleCapture.id)).group_by(VehicleCapture.vehicle_type)
    ).all()
    fine_rows = db.execute(
        select(VehicleCapture.fine_status, func.count(VehicleCapture.id)).group_by(VehicleCapture.fine_status)
    ).all()

    return PaginatedVehiclesResponse(
        items=[serialize_vehicle(r) for r in rows],
        total=total,
        type_counts={str(r[0]): int(r[1]) for r in type_rows},
        fine_status_counts={str(r[0]): int(r[1]) for r in fine_rows},
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def update_plate_fine(
    db: Session,
    vehicle_id: int,
    payload: UpdatePlateFineRequest,
) -> VehicleCaptureResponse:
    item = db.get(VehicleCapture, vehicle_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plate capture record not found.")

    if payload.plate_number is not None:
        cleaned = re.sub(r"[^A-Z0-9 -]", "", payload.plate_number.upper()).strip()
        item.plate_number = cleaned[:32] or None
    if payload.fine_status is not None:
        item.fine_status = payload.fine_status
    if payload.fine_notes is not None:
        item.fine_notes = payload.fine_notes.strip()[:255] or None

    db.commit()
    db.refresh(item)
    return serialize_vehicle(item)


def _cleanup_unreferenced_vehicle_file(db: Session, path: Optional[str]) -> None:
    if not path:
        return
    from app.models.alert import SafetyAlert
    from app.models.detection import DetectionRecord

    refs = (
        int(db.execute(select(func.count(VehicleCapture.id)).where(
            (VehicleCapture.captured_image_path == path) | (VehicleCapture.cropped_image_path == path)
        )).scalar() or 0)
        + int(db.execute(select(func.count(DetectionRecord.id)).where(DetectionRecord.processed_file_path == path)).scalar() or 0)
        + int(db.execute(select(func.count(SafetyAlert.id)).where(SafetyAlert.captured_image_path == path)).scalar() or 0)
    )
    if refs == 0:
        safe_delete_db_file(path)


def delete_vehicle_capture(db: Session, vehicle_id: int) -> None:
    item = db.get(VehicleCapture, vehicle_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plate capture record not found.")
    paths = {p for p in (item.captured_image_path, item.cropped_image_path) if p}
    db.delete(item)
    db.commit()
    for p in paths:
        _cleanup_unreferenced_vehicle_file(db, p)


def delete_filtered_vehicle_captures(
    db: Session,
    *,
    vehicle_type: Optional[str] = None,
    source_type: Optional[str] = None,
    fine_status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> int:
    query = _apply_filters(
        select(VehicleCapture),
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date,
        end_date=end_date,
    )
    rows = db.execute(query).scalars().all()
    if not rows:
        return 0
    paths = {p for r in rows for p in (r.captured_image_path, r.cropped_image_path) if p}
    count = len(rows)
    for r in rows:
        db.delete(r)
    db.commit()
    for p in paths:
        _cleanup_unreferenced_vehicle_file(db, p)
    return count


def _sanitize_csv(value: object) -> str:
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def export_vehicles_csv(
    db: Session,
    *,
    vehicle_type: Optional[str] = None,
    source_type: Optional[str] = None,
    fine_status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    query = _apply_filters(
        select(VehicleCapture),
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date,
        end_date=end_date,
    )
    rows = db.execute(query.order_by(VehicleCapture.created_at.desc(), VehicleCapture.id.desc())).scalars().all()
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "Evidence ID",
        "Alert ID",
        "Detection ID",
        "Date",
        "Time (UTC)",
        "Source",
        "Plate Number",
        "Fine Status",
        "Notes",
        "Confidence (%)",
        "Crop Source",
        "Plate Image",
        "Evidence Frame",
    ])
    for r in rows:
        writer.writerow([
            r.id,
            r.alert_id or "",
            r.detection_id or "",
            r.created_at.strftime("%Y-%m-%d"),
            r.created_at.strftime("%H:%M:%S"),
            _sanitize_csv(r.source_type),
            _sanitize_csv(r.plate_number or "Pending Verification"),
            _sanitize_csv(r.fine_status),
            _sanitize_csv(r.fine_notes or ""),
            f"{float(r.confidence):.2f}",
            _sanitize_csv(r.plate_crop_source or ""),
            _sanitize_csv(r.cropped_image_path or ""),
            _sanitize_csv(r.captured_image_path or ""),
        ])
    return out.getvalue()


def export_vehicles_json(
    db: Session,
    *,
    vehicle_type: Optional[str] = None,
    source_type: Optional[str] = None,
    fine_status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    query = _apply_filters(
        select(VehicleCapture),
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date,
        end_date=end_date,
    )
    rows = db.execute(query.order_by(VehicleCapture.created_at.desc(), VehicleCapture.id.desc())).scalars().all()
    return json.dumps([serialize_vehicle(r).model_dump(mode="json") for r in rows], indent=2)
