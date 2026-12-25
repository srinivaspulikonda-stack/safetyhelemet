"""SQLAlchemy ORM models matching the safety_helmet_detection MySQL schema."""

from app.models.admin import Admin
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.models.vehicle import VehicleCapture

__all__ = ["Admin", "DetectionRecord", "SafetyAlert", "VehicleCapture"]
