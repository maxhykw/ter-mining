"""
OFAT router.

Global endpoints (pre-computed CSVs in experiments/results/tables/):
  GET  /api/ofat/global/dimensions
  GET  /api/ofat/global/{mode}/{dimension}

Per-job endpoints (real SPMF runs saved inside each job directory):
  POST /api/ofat/run/{job_id}          — start background OFAT run
  GET  /api/ofat/status/{job_id}       — poll progress
  GET  /api/ofat/results/{job_id}      — fetch results when done
"""

from __future__ import annotations

import json
import os

from fastapi import APIRouter, HTTPException

from backend.services import ofat_runner
from backend.services.job_manager import get_job, get_job_dir, JOBS_DIR

router = APIRouter(prefix="/ofat", tags=["OFAT"])

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GLOBAL_RESULTS_DIR = os.path.join(_ROOT, "experiments", "results", "tables")


# ── Global (pre-computed) endpoints ──────────────────────────────────────────

@router.get("/global/dimensions")
def global_dimensions() -> dict:
    """List available pre-computed (mode, dimension) pairs."""
    if not os.path.isdir(GLOBAL_RESULTS_DIR):
        return {"dimensions": []}
    dims = []
    for fname in sorted(os.listdir(GLOBAL_RESULTS_DIR)):
        if not fname.endswith("_results.json"):
            continue
        stem  = fname[: -len("_results.json")]
        parts = stem.split("_", 1)
        if len(parts) == 2:
            dims.append({"mode": parts[0], "dimension": parts[1]})
    return {"dimensions": dims}


@router.get("/global/{mode}/{dimension}")
def global_results(mode: str, dimension: str) -> list:
    """Return pre-computed OFAT rows for one (mode, dimension) pair."""
    path = os.path.join(GLOBAL_RESULTS_DIR, f"{mode}_{dimension}_results.json")
    if not os.path.exists(path):
        raise HTTPException(404, f"No pre-computed results for {mode}/{dimension}")
    with open(path) as f:
        return json.load(f)


# ── Per-job endpoints ─────────────────────────────────────────────────────────

@router.post("/run/{job_id}", status_code=202)
def run_for_job(job_id: str) -> dict:
    """Start OFAT experiments in the background for an existing job."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found")
    if job.status != "done":
        raise HTTPException(400, f"Job {job_id} is not done yet (status={job.status})")

    job_dir  = get_job_dir(job_id)
    cfg_path = os.path.join(job_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise HTTPException(404, "Job config.json not found")

    with open(cfg_path) as f:
        config_dict = json.load(f)

    ofat_runner.start(job_id, config_dict, job_dir)
    return {"job_id": job_id, "status": "running"}


@router.get("/status/{job_id}")
def status_for_job(job_id: str) -> dict:
    """Poll the OFAT experiment status for a job."""
    state = ofat_runner.get_state(job_id)
    if state is None:
        # Check if results file already exists from a previous run
        results_path = os.path.join(get_job_dir(job_id), "dataset_ofat_results.json")
        if os.path.exists(results_path):
            return {"job_id": job_id, "status": "done", "progress": 1.0, "error": None}
        return {"job_id": job_id, "status": "idle", "progress": 0.0, "error": None}
    return {"job_id": job_id, **state}


@router.get("/results/{job_id}")
def results_for_job(job_id: str) -> dict:
    """Return OFAT results saved in the job directory."""
    results_path = os.path.join(get_job_dir(job_id), "dataset_ofat_results.json")
    if not os.path.exists(results_path):
        raise HTTPException(404, "OFAT results not found. Run POST /api/ofat/run/{job_id} first.")
    with open(results_path) as f:
        return json.load(f)
