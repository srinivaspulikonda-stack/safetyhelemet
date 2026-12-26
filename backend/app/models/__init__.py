"""SQLAlchemy ORM models matching the safety_helmet_detection schema."""

from app.models.admin import Admin
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.models.detection_event import DetectionEvent
from app.models.vehicle import VehicleCapture

__all__ = ["Admin", "DetectionEvent", "DetectionRecord", "SafetyAlert", "VehicleCapture"]
