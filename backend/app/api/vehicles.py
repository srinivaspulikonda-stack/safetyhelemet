"""Bike number plate evidence listing, fine filing updates, export, and deletion routes."""

from datetime import date
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.detection import BulkDeleteResponse, DeleteRecordResponse
from app.schemas.vehicle import (
    PaginatedVehiclesResponse,
    UpdatePlateFineRequest,
    VehicleCaptureResponse,
)
from app.services.vehicle_service import (
    delete_filtered_vehicle_captures,
    delete_vehicle_capture,
    export_vehicles_csv,
    export_vehicles_json,
    list_vehicle_captures,
    update_plate_fine,
)

router = APIRouter(prefix="/vehicles", tags=["Bike Number Plates & Fines"])


@router.get("", response_model=PaginatedVehiclesResponse)
def get_vehicles(
    vehicle_type: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
    fine_status: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> PaginatedVehiclesResponse:
    return list_vehicle_captures(
        db,
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        page=page,
        page_size=page_size,
    )


@router.get("/export")
def export_vehicles(
    format: Literal["csv", "json"] = Query(default="csv"),
    vehicle_type: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
    fine_status: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> Response:
    kwargs = dict(
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    if format == "json":
        body = export_vehicles_json(db, **kwargs)
        return Response(
            content=body.encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="bike_number_plates_fines.json"'},
        )
    body = export_vehicles_csv(db, **kwargs)
    return Response(
        content=body.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="bike_number_plates_fines.csv"'},
    )


@router.patch("/{vehicle_id}", response_model=VehicleCaptureResponse)
def patch_vehicle_fine(
    vehicle_id: int,
    payload: UpdatePlateFineRequest,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> VehicleCaptureResponse:
    return update_plate_fine(db, vehicle_id, payload)


@router.delete("", response_model=BulkDeleteResponse)
def clear_vehicles(
    vehicle_type: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
    fine_status: Optional[str] = Query(default=None),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> BulkDeleteResponse:
    deleted = delete_filtered_vehicle_captures(
        db,
        vehicle_type=vehicle_type,
        source_type=source_type,
        fine_status=fine_status,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    return BulkDeleteResponse(
        message=f"Deleted {deleted} plate capture(s).",
        deleted_count=deleted,
    )


@router.delete("/{vehicle_id}", response_model=DeleteRecordResponse)
def remove_vehicle(
    vehicle_id: int,
    db: Session = Depends(get_db),
    _admin: Admin = Depends(get_current_admin),
) -> DeleteRecordResponse:
    delete_vehicle_capture(db, vehicle_id)
    return DeleteRecordResponse(
        message="Plate capture deleted successfully.",
        deleted_id=vehicle_id,
    )
