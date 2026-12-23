"""JWT-protected media streaming endpoints for uploaded and processed files."""

import mimetypes

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_current_admin
from app.models.admin import Admin
from app.services.storage import resolve_safe_media_path

router = APIRouter(prefix="/files", tags=["Protected Media"])


@router.get("/{bucket}/{filename}")
def get_protected_file(
    bucket: str,
    filename: str,
    download: bool = Query(default=False),
    _admin: Admin = Depends(get_current_admin),
) -> FileResponse:
    path = resolve_safe_media_path(bucket, filename)
    media_type, _ = mimetypes.guess_type(str(path))
    if not media_type:
        media_type = "application/octet-stream"

    headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{path.name}"'

    return FileResponse(path=str(path), media_type=media_type, headers=headers)
