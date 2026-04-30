"""
GET /api/jobs            — list all jobs
GET /api/jobs/{job_id}   — poll a single job's status
GET /api/jobs/{job_id}/stream — SSE stream of real-time log lines
"""

from __future__ import annotations

import asyncio
from typing import List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.schemas import JobResult, JobStatusResponse
from backend.services import job_manager

router = APIRouter()


@router.get("/jobs", response_model=List[dict])
async def list_jobs() -> List[dict]:
    """Return a summary of all submitted jobs (most recent first)."""
    return job_manager.list_jobs()


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str) -> JobStatusResponse:
    """
    Poll the status of a generation job.

    Possible status values:
    - ``pending``  — queued, not yet started
    - ``running``  — actively generating
    - ``done``     — complete; ``result`` field is populated
    - ``error``    — failed; ``error`` field contains the message
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    result = None
    if job.result:
        result = JobResult(
            statistics=job.result["statistics"],
            files=job.result["files"],
        )

    return JobStatusResponse(
        job_id=job.job_id,
        mode=job.mode,
        name=job.name,
        status=job.status,
        progress=job.progress,
        logs=list(job.logs),
        result=result,
        error=job.error,
    )


@router.get("/jobs/{job_id}/stream")
async def stream_job_logs(job_id: str) -> StreamingResponse:
    """
    Server-Sent Events stream of log lines for *job_id*.

    Each event is a plain-text log line.  The stream closes once the job
    reaches ``done`` or ``error`` status.

    Example client usage::

        const es = new EventSource('/api/jobs/abc123/stream');
        es.onmessage = (e) => console.log(e.data);
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    async def _event_generator():
        sent = 0
        while True:
            logs = job.logs          # list reference; appends are atomic in CPython
            while sent < len(logs):
                yield f"data: {logs[sent]}\n\n"
                sent += 1

            if job.status in ("done", "error"):
                yield f"data: [STATUS:{job.status}]\n\n"
                break

            await asyncio.sleep(0.4)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering if behind proxy
        },
    )
