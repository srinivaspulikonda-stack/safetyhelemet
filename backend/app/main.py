"""FastAPI application entrypoint for Safety Helmet Detection and Monitoring System."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import alerts, auth, dashboard, detection, files, reports, vehicles
from app.core.config import get_settings
from app.services.storage import ensure_storage_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_storage_dirs()
    settings = get_settings()
    logger.info("Starting %s", settings.app_name)
    logger.info("Model path configured as: %s", settings.display_model_path)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Real-time safety helmet detection and monitoring API powered by "
            "YOLOv8, OpenCV, FastAPI, SQLAlchemy ORM, and MySQL."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
        expose_headers=["Content-Disposition"],
    )

    prefix = settings.api_prefix
    app.include_router(auth.router, prefix=prefix)
    app.include_router(dashboard.router, prefix=prefix)
    app.include_router(detection.router, prefix=prefix)
    app.include_router(alerts.router, prefix=prefix)
    app.include_router(reports.router, prefix=prefix)
    app.include_router(vehicles.router, prefix=prefix)
    app.include_router(files.router, prefix=prefix)

    @app.get(f"{prefix}/health", tags=["Health"])
    def health_check():
        return {"status": "ok", "service": settings.app_name}

    return app


app = create_app()
