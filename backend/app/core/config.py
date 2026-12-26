from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from pydantic import Field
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

    # Database (Supabase PostgreSQL primary; also supports MySQL and SQLite)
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

    # YOLOv8 / YOLO11 Helmet Model & 3-State Classification Configuration
    # Defaults are conservative starting points; calibrate with training/evaluate_model.py
    model_path: str = "models/best.pt"
    secondary_helmet_model_path: str = "models/hardhat_s.pt"
    # Disabled by default to avoid extra CPU cost and 1-epoch secondary model noise
    enable_secondary_ensemble: bool = False
    # Raw detector confidence floor (kept low enough for conflict checks & ByteTrack stage-2)
    confidence_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    # Per-class confirmation thresholds (detections below these become Uncertain or dropped)
    helmet_min_confidence: float = Field(default=0.55, ge=0.05, le=0.99)
    no_helmet_min_confidence: float = Field(default=0.40, ge=0.05, le=0.99)
    # Floor for keeping ambiguous/borderline detections visible as Uncertain
    uncertain_min_confidence: float = Field(default=0.28, ge=0.05, le=0.95)
    # Minimum gap between overlapping Helmet vs No-Helmet confidence to pick a winner
    classification_conflict_margin: float = Field(default=0.15, ge=0.0, le=0.90)
    iou_threshold: float = Field(default=0.45, ge=0.10, le=0.95)
    helmet_imgsz_image: int = Field(default=640, ge=256, le=1280)
    helmet_imgsz_video: int = Field(default=640, ge=256, le=1280)
    helmet_imgsz_live: int = Field(default=640, ge=256, le=1280)
    helmet_class_names: str = ""
    no_helmet_class_names: str = ""

    # Low-light enhancement (LAB CLAHE)
    enable_low_light_enhancement: bool = True
    low_light_mean_threshold: float = Field(default=95.0, ge=0.0, le=255.0)
    low_light_std_threshold: float = Field(default=35.0, ge=0.0, le=128.0)

    # Person Tracking & Temporal Vote Stabilization (ByteTrack-style or legacy IoU)
    tracker_type: Literal["bytetrack", "iou"] = "bytetrack"
    track_high_confidence: float = Field(default=0.45, ge=0.10, le=0.99)
    track_low_confidence: float = Field(default=0.20, ge=0.05, le=0.95)
    track_iou_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    track_max_age_frames: int = Field(default=30, ge=1, le=600)
    track_max_age_seconds: float = Field(default=3.0, ge=0.5, le=60.0)
    track_vote_window: int = Field(default=7, ge=1, le=60)
    track_vote_decay_seconds: float = Field(default=5.0, ge=0.5, le=120.0)
    track_min_observations: int = Field(default=2, ge=1, le=30)
    track_min_vote_ratio: float = Field(default=0.60, ge=0.50, le=1.0)
    track_confirm_margin: float = Field(default=0.15, ge=0.0, le=1.0)
    track_box_smoothing_alpha: float = Field(default=0.70, ge=0.10, le=1.0)
    track_max_live_tracks: int = Field(default=200, ge=10, le=2000)

    # Optional Modular Motorcycle & Number Plate Capture Models
    # Missing optional models or OCR never block helmet detection.
    enable_plate_features: bool = True
    vehicle_model_path: str = "models/yolov8n.pt"
    vehicle_confidence_threshold: float = Field(default=0.30, ge=0.05, le=0.99)
    plate_model_path: str = "models/plate_detector.pt"
    plate_confidence_threshold: float = Field(default=0.25, ge=0.05, le=0.99)
    vehicle_capture_cooldown_seconds: float = 15.0
    video_max_vehicle_captures: int = 10
    video_vehicle_cooldown_seconds: float = 4.0

    # Upload limits (MB)
    max_image_size_mb: int = 10
    max_video_size_mb: int = 150
    max_live_frame_size_mb: int = 5

    # Video & Live processing controls
    video_default_frame_skip: int = Field(default=2, ge=1, le=10)
    video_max_alerts: int = Field(default=10, ge=1, le=100)
    video_alert_cooldown_seconds: float = Field(default=5.0, ge=0.0, le=300.0)
    video_max_width: int = Field(default=1280, ge=320, le=3840)
    live_violation_confirm_frames: int = Field(default=3, ge=1, le=30)
    live_alert_cooldown_seconds: float = Field(default=15.0, ge=0.0, le=600.0)
    live_record_interval_seconds: float = Field(default=15.0, ge=1.0, le=600.0)
    live_max_width: int = Field(default=960, ge=320, le=1920)
    live_frame_interval_ms: int = Field(default=400, ge=100, le=5000)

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
