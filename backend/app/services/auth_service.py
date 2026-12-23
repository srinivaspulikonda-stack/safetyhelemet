"""Authentication business logic."""

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.security import create_access_token, verify_password
from app.models.admin import Admin


def authenticate_admin(db: Session, username_or_email: str, password: str) -> Admin | None:
    """Verify admin credentials by username or email."""
    identifier = username_or_email.strip()
    admin = db.execute(
        select(Admin).where(or_(Admin.username == identifier, Admin.email == identifier))
    ).scalar_one_or_none()
    if admin is None:
        return None
    if not verify_password(password, admin.hashed_password):
        return None
    return admin


def issue_admin_token(admin: Admin) -> tuple[str, int]:
    """Generate a JWT access token for an authenticated admin."""
    token, expires_in, _jti = create_access_token(subject=str(admin.id), username=admin.username)
    return token, expires_in
