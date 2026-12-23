"""Database bootstrap script: ensures schema exists and seeds the default admin account.

Run from backend/:
    python -m app.database.init_db
"""

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_password
from app.database.base import Base
from app.database.connection import get_engine, get_session_factory
from app.models import Admin  # noqa: F401 - registers ORM metadata

logger = logging.getLogger(__name__)


def seed_default_admin(db: Session) -> bool:
    """Create the default admin account if no matching username/email exists.

    Returns True if a new admin was created, False if already present.
    """
    settings = get_settings()
    existing = db.execute(
        select(Admin).where(
            (Admin.username == settings.default_admin_username)
            | (Admin.email == settings.default_admin_email)
        )
    ).scalar_one_or_none()

    if existing is not None:
        return False

    admin = Admin(
        username=settings.default_admin_username,
        email=settings.default_admin_email,
        hashed_password=hash_password(settings.default_admin_password),
    )
    db.add(admin)
    db.commit()
    logger.info("Seeded default admin account '%s'", settings.default_admin_username)
    return True


def init_database(create_tables: bool = True) -> None:
    """Initialize tables (for initial setup) and seed default admin."""
    if create_tables:
        Base.metadata.create_all(bind=get_engine())
    db = get_session_factory()()
    try:
        created = seed_default_admin(db)
        if created:
            settings = get_settings()
            print(f"Created default admin: {settings.default_admin_username} ({settings.default_admin_email})")
        else:
            print("Default admin account already exists.")
    finally:
        db.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_database(create_tables=True)
