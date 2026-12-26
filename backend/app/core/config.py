from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Safety Helmet Detection and Monitoring System"
    environment: str = "development"
    debug: bool = False
    api_prefix: str = "/api"

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Database (MySQL primary; configure DATABASE_URL in backend/.env)
    database_url: str = "mysql+pymysql://root:password@localhost:3306/safety_helmet_detection"

    # JWT Security (set AUTH_REQUIRED=true to enable login enforcement)
    auth_required: bool = False
    secret_key: str = "dev-insecure-change-me-in-production-min-32-chars"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 480

    # Default Admin Seed
    default_admin_username: str = "admin"
    default_admin_email: str = "admin@safetyhelmet.local"
    default_admin_password: str = "Admin@12345"

    # YOLOv8 Consensus Helmet Ensemble (YOLOv8n + YOLOv8s hard-hat models)
    model_path: str = "models/best.pt"
    secondary_helmet_model_path: str = "models/hardhat_s.pt"
    confidence_threshold: float = 0.30
    helmet_min_confidence: float = 0.50
    no_helmet_min_confidence: float = 0.32
    iou_threshold: float = 0.45
    helmet_imgsz_image: int = 640
    helmet_imgsz_video: int = 640
    helmet_imgsz_live: int = 640
    helmet_class_names: str = ""
    no_helmet_class_names: str = ""

    # YOLOv8 Bike & Number Plate Capture Models (silent bike localization + clean plate crop)
    vehicle_model_path: str = "models/yolov8n.pt"
    vehicle_confidence_threshold: float = 0.30
    plate_model_path: str = "models/plate_detector.pt"
    plate_confidence_threshold: float = 0.25
    vehicle_capture_cooldown_seconds: float = 15.0
    video_max_vehicle_captures: int = 10
    video_vehicle_cooldown_seconds: float = 4.0
    live_violation_confirm_frames: int = 2

    # Upload limits (MB)
    max_image_size_mb: int = 10
    max_video_size_mb: int = 150
    max_live_frame_size_mb: int = 5

    # Video & Live processing controls
    video_default_frame_skip: int = 2
    video_max_alerts: int = 10
    video_alert_cooldown_seconds: float = 5.0
    video_max_width: int = 1280
    live_alert_cooldown_seconds: float = 15.0
    live_record_interval_seconds: float = 15.0

    # Storage directories
    upload_dir: Path = BACKEND_DIR / "uploads"
    processed_dir: Path = BACKEND_DIR / "processed"

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_model_path(self) -> Path:
        path = Path(self.model_path)
        return path if path.is_absolute() else (BACKEND_DIR / path)

    @property
    def display_model_path(self) -> str:
        resolved = self.resolved_model_path
        try:
            rel = resolved.relative_to(BACKEND_DIR)
            return f"backend/{rel.as_posix()}"
        except ValueError:
            return str(resolved)

    @property
    def resolved_secondary_model_path(self) -> Path:
        path = Path(self.secondary_helmet_model_path)
        return path if path.is_absolute() else (BACKEND_DIR / path)

    @property
    def resolved_vehicle_model_path(self) -> Path:
        path = Path(self.vehicle_model_path)
        return path if path.is_absolute() else (BACKEND_DIR / path)

    @property
    def display_vehicle_model_path(self) -> str:
        resolved = self.resolved_vehicle_model_path
        try:
            rel = resolved.relative_to(BACKEND_DIR)
            return f"backend/{rel.as_posix()}"
        except ValueError:
            return str(resolved)

    @property
    def resolved_plate_model_path(self) -> Path:
        path = Path(self.plate_model_path)
        return path if path.is_absolute() else (BACKEND_DIR / path)

    @property
    def display_plate_model_path(self) -> str:
        resolved = self.resolved_plate_model_path
        try:
            rel = resolved.relative_to(BACKEND_DIR)
            return f"backend/{rel.as_posix()}"
        except ValueError:
            return str(resolved)

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @property
    def max_live_frame_size_bytes(self) -> int:
        return self.max_live_frame_size_mb * 1024 * 1024

    @property
    def custom_helmet_classes(self) -> List[str]:
        return [item.strip() for item in self.helmet_class_names.split(",") if item.strip()]

    @property
    def custom_no_helmet_classes(self) -> List[str]:
        return [item.strip() for item in self.no_helmet_class_names.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
