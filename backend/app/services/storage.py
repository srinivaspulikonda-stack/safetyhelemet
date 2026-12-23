"""Safe file upload validation, storage, path resolution, and cleanup utilities."""

from pathlib import Path
import re
from typing import Optional, Set
import uuid

from fastapi import HTTPException, UploadFile, status

from app.core.config import get_settings

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")
_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def ensure_storage_dirs() -> None:
    """Create upload and processed media directories if missing."""
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)


def validate_extension(filename: Optional[str], allowed_extensions: Set[str], kind: str) -> str:
    """Validate uploaded filename extension and return lowercase extension."""
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {kind} must have a valid filename.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {kind} format '{ext or 'unknown'}'. Allowed formats: {allowed_str}.",
        )
    return ext


async def save_upload_file(
    upload: UploadFile,
    *,
    allowed_extensions: Set[str],
    max_size_bytes: int,
    kind: str,
    prefix: str,
) -> tuple[Path, str]:
    """Stream an UploadFile to backend/uploads with strict extension and size enforcement.

    Returns (absolute_path, relative_db_path).
    """
    ensure_storage_dirs()
    settings = get_settings()
    ext = validate_extension(upload.filename, allowed_extensions, kind)

    unique_name = f"{prefix}_{uuid.uuid4().hex}{ext}"
    dest = (settings.upload_dir / unique_name).resolve()
    total_written = 0

    try:
        with dest.open("wb") as handle:
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_size_bytes:
                    handle.close()
                    dest.unlink(missing_ok=True)
                    max_mb = max_size_bytes // (1024 * 1024)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Uploaded {kind} exceeds the maximum allowed size of {max_mb} MB.",
                    )
                handle.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded {kind}.",
        ) from exc

    if total_written == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {kind} file is empty.",
        )

    return dest, f"uploads/{unique_name}"


async def read_upload_bytes_limited(upload: UploadFile, max_size_bytes: int, kind: str) -> bytes:
    """Read an uploaded file into memory while enforcing a hard size cap."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_size_bytes:
            max_mb = max_size_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded {kind} exceeds the maximum allowed size of {max_mb} MB.",
            )
        chunks.append(chunk)

    data = b"".join(chunks)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {kind} frame is empty.",
        )
    return data


def new_processed_path(prefix: str, extension: str) -> tuple[Path, str]:
    """Allocate a unique filename inside backend/processed."""
    ensure_storage_dirs()
    settings = get_settings()
    ext = extension if extension.startswith(".") else f".{extension}"
    filename = f"{prefix}_{uuid.uuid4().hex}{ext.lower()}"
    return (settings.processed_dir / filename).resolve(), f"processed/{filename}"


def resolve_safe_media_path(bucket: str, filename: str) -> Path:
    """Safely resolve a file path inside uploads or processed, preventing path traversal."""
    settings = get_settings()
    if bucket == "uploads":
        base_dir = settings.upload_dir.resolve()
    elif bucket == "processed":
        base_dir = settings.processed_dir.resolve()
    else:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Invalid media bucket.")

    if not _SAFE_FILENAME_RE.match(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")

    target = (base_dir / filename).resolve()
    try:
        target.relative_to(base_dir)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.") from exc

    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found.")
    return target


def db_path_to_api_url(db_path: Optional[str]) -> Optional[str]:
    """Convert a stored relative path like 'processed/foo.jpg' to '/api/files/processed/foo.jpg'."""
    if not db_path:
        return None
    normalized = db_path.replace("\\", "/").lstrip("/")
    if normalized.startswith("processed/"):
        filename = normalized.split("/", 1)[1]
        return f"/api/files/processed/{filename}"
    if normalized.startswith("uploads/"):
        filename = normalized.split("/", 1)[1]
        return f"/api/files/uploads/{filename}"
    return None


def safe_delete_db_file(db_path: Optional[str]) -> None:
    """Remove a stored media file from disk if it safely resides in uploads/ or processed/."""
    if not db_path:
        return
    normalized = db_path.replace("\\", "/").lstrip("/")
    if "/" not in normalized:
        return
    bucket, filename = normalized.split("/", 1)
    if bucket not in {"uploads", "processed"}:
        return
    if not _SAFE_FILENAME_RE.match(filename) or ".." in filename:
        return

    settings = get_settings()
    base_dir = (settings.upload_dir if bucket == "uploads" else settings.processed_dir).resolve()
    target = (base_dir / filename).resolve()
    try:
        target.relative_to(base_dir)
    except ValueError:
        return
    if target.is_file():
        try:
            target.unlink()
        except OSError:
            pass
