"""
GET /api/download/{job_id}/{file_key}  — download a generated output file.

``file_key`` matches the keys in JobResult.files, e.g.:
  dataset, groundtruth, item_names, metadata, profits, decoupling
"""

from __future__ import annotations

import mimetypes
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.services import job_manager

router = APIRouter()

# Map file extensions to sensible Content-Disposition filenames
_CONTENT_TYPE: dict[str, str] = {
    ".dat":  "text/plain",
    ".json": "application/json",
    ".csv":  "text/csv",
    ".txt":  "text/plain",
    ".png":  "image/png",
}


@router.get("/download/{job_id}/{file_key}")
async def download_file(job_id: str, file_key: str) -> FileResponse:
    """
    Download one output file produced by a completed job.

    Args:
        job_id:   The job identifier returned by POST /api/generate.
        file_key: One of the keys in the ``files`` dict of the job result
                  (e.g. ``dataset``, ``groundtruth``, ``item_names``,
                   ``metadata``, ``profits``, ``decoupling``).
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job.status != "done":
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is not complete yet (status: {job.status}).",
        )
    if job.result is None or file_key not in job.result["files"]:
        raise HTTPException(
            status_code=404,
            detail=f"File key '{file_key}' not found for job '{job_id}'. "
                   f"Available keys: {list(job.result['files'].keys())}",
        )

    filename = job.result["files"][file_key]
    job_dir = job_manager.get_job_dir(job_id)
    full_path = os.path.join(job_dir, filename)

    if not os.path.exists(full_path):
        raise HTTPException(
            status_code=404,
            detail=f"File '{filename}' not found on disk.",
        )

    ext = os.path.splitext(filename)[1].lower()
    media_type = _CONTENT_TYPE.get(ext, "application/octet-stream")

    return FileResponse(
        path=full_path,
        filename=filename,
        media_type=media_type,
    )
