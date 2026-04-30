"""
Async job manager.

Wraps the synchronous generate_dataset() call in a background thread
so FastAPI stays non-blocking.  Jobs are stored in memory; output files
land in datasets/jobs/{job_id}/.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

# Ensure the project root is importable regardless of how uvicorn is launched.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from generator.generate import generate_dataset  # noqa: E402  (after sys.path fix)

JOBS_DIR = os.path.join(_ROOT, "datasets", "jobs")


# ---------------------------------------------------------------------------
# Job state
# ---------------------------------------------------------------------------

@dataclass
class JobState:
    """In-memory state for a single generation job.

    Attributes:
        job_id: Unique 12-character hex identifier.
        name: Optional human-readable dataset label supplied by the user.
        status: One of ``pending``, ``running``, ``done``, ``error``.
        progress: Completion fraction in [0.0, 1.0].
        logs: Timestamped log lines appended during execution.
        result: Populated once status is ``done`` with statistics and file map.
        error: Human-readable error message when status is ``error``.
    """

    job_id: str
    mode: str = "fim"
    name: Optional[str] = None    # human-readable label
    status: str = "pending"       # pending | running | done | error
    progress: float = 0.0         # 0.0 – 1.0
    logs: List[str] = field(default_factory=list)
    result: Optional[dict] = None
    error: Optional[str] = None


_jobs: Dict[str, JobState] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ts() -> str:
    """Return current time as HH:MM:SS string."""
    return datetime.now().strftime("%H:%M:%S")


def _api_keys_path() -> Optional[str]:
    """Return the path to api_keys.yaml if it exists, else None."""
    path = os.path.join(_ROOT, "configs", "api_keys.yaml")
    return path if os.path.exists(path) else None


def _run_job(
    job_id: str,
    config_dict: dict,
    use_mock_llm: bool,
    llm_api_override: Optional[dict] = None,
    name: Optional[str] = None,
) -> None:
    """
    Background thread target.
    Writes a temporary config file then calls generate_dataset().
    All progress/log updates go through _lock so the API can read safely.
    """
    job = _jobs[job_id]
    job_dir = os.path.join(JOBS_DIR, job_id)

    def _log(msg: str) -> None:
        stamped = f"[{_ts()}] {msg.strip()}"
        with _lock:
            job.logs.append(stamped)

    try:
        os.makedirs(job_dir, exist_ok=True)

        # Persist human-readable name
        if name:
            with open(os.path.join(job_dir, "dataset_name.txt"), "w") as f:
                f.write(name)

        # Write config to disk (generate_dataset expects a file path)
        config_path = os.path.join(job_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        with _lock:
            job.status = "running"
            job.progress = 0.05

        _log(
            f"Job started — mode={config_dict['mode'].upper()}, "
            f"transactions={config_dict['num_transactions']}, "
            f"items={config_dict['num_items']}"
        )

        def _progress(value: float) -> None:
            with _lock:
                job.progress = value

        # Output prefix: all generated files land inside job_dir
        output_prefix = os.path.join(job_dir, "dataset")

        result = generate_dataset(
            config_path=config_path,
            api_keys_path=_api_keys_path(),
            use_mock_llm=use_mock_llm,
            llm_api_override=llm_api_override,
            output_prefix=output_prefix,
            verbose=False,
            log_callback=_log,
            progress_callback=_progress,
        )

        stats = result.get("statistics", {})
        files = result.get("files", {})

        # Store only basenames — the download router resolves the full path
        relative_files = {k: os.path.basename(v) for k, v in files.items()}

        with _lock:
            job.status = "done"
            job.progress = 1.0
            job.result = {"statistics": stats, "files": relative_files}

        _log(
            f"Done — {stats.get('num_transactions', '?')} transactions, "
            f"{stats.get('num_items', '?')} distinct items, "
            f"avg length {stats.get('avg_length', 0):.2f}, "
            f"density {stats.get('actual_density', 0):.4f}"
        )

    except Exception as exc:
        with _lock:
            job.status = "error"
            job.error = str(exc)
        _log(f"ERROR: {exc}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def submit_job(
    config_dict: dict,
    use_mock_llm: bool = False,
    llm_api_override: Optional[dict] = None,
    name: Optional[str] = None,
) -> str:
    """
    Create a new job and start it in a daemon thread.

    Args:
        config_dict:   Dict compatible with GeneratorConfig.from_dict().
        use_mock_llm:  If True, skip all real LLM calls.
        llm_api_override: Optional provider-specific override fields
                         (api_key/base_url/model).
        name:          Optional human-readable label for the dataset.

    Returns:
        The new job_id string.
    """
    os.makedirs(JOBS_DIR, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]

    with _lock:
        _jobs[job_id] = JobState(
            job_id=job_id,
            mode=config_dict.get("mode", "fim"),
            name=name,
        )

    t = threading.Thread(
        target=_run_job,
        args=(job_id, config_dict, use_mock_llm, llm_api_override, name),
        daemon=True,
        name=f"job-{job_id}",
    )
    t.start()
    return job_id


def get_job(job_id: str) -> Optional[JobState]:
    """Return the JobState for *job_id*, or None if not found."""
    return _jobs.get(job_id)


def get_job_dir(job_id: str) -> str:
    """Return the filesystem directory where a job's output files live."""
    return os.path.join(JOBS_DIR, job_id)


def list_jobs() -> List[dict]:
    """Return a summary list of all known jobs (most recent first)."""
    with _lock:
        return [
            {
                "job_id": j.job_id,
                "mode": j.mode,
                "name": j.name,
                "status": j.status,
                "progress": j.progress,
            }
            for j in reversed(list(_jobs.values()))
        ]


def _discover_job_files(job_dir: str) -> dict:
    """Discover generated file keys from disk for restored jobs.

    Older metadata files may not contain every downloadable file key because
    metadata is itself written before its key is appended, or because a job was
    produced by an older backend. The download router only needs basenames, so
    recover the standard dataset_* files directly from the job directory.
    """
    candidates = {
        "dataset":     "dataset.dat",
        "groundtruth": "dataset_groundtruth.json",
        "item_names":  "dataset_item_names.json",
        "metadata":    "dataset_metadata.json",
        "validation":  "dataset_validation.json",
        "profits":     "dataset_profits.txt",
        "decoupling":  "dataset_decoupling.json",
    }
    return {
        key: filename
        for key, filename in candidates.items()
        if os.path.exists(os.path.join(job_dir, filename))
    }


# ---------------------------------------------------------------------------
# Disk restore (runs once at import time)
# ---------------------------------------------------------------------------

def _restore_from_disk() -> None:
    """
    Reconstruct in-memory job state from on-disk outputs after a server restart.

    For each sub-directory of JOBS_DIR:
    - If dataset_metadata.json exists  → status = "done"   (completed job)
    - If only config.json exists       → status = "error"  (interrupted job)
    """
    if not os.path.isdir(JOBS_DIR):
        return

    for job_id in sorted(os.listdir(JOBS_DIR)):
        job_dir = os.path.join(JOBS_DIR, job_id)
        if not os.path.isdir(job_dir) or job_id in _jobs:
            continue

        metadata_path = os.path.join(job_dir, "dataset_metadata.json")
        config_path   = os.path.join(job_dir, "config.json")

        # Restore human-readable name if it was saved
        name_path = os.path.join(job_dir, "dataset_name.txt")
        saved_name: Optional[str] = None
        if os.path.exists(name_path):
            try:
                with open(name_path) as f:
                    saved_name = f.read().strip() or None
            except Exception:
                pass

        if os.path.exists(metadata_path):
            try:
                with open(metadata_path) as f:
                    meta = json.load(f)

                stats = meta.get("statistics", {})
                mode = (meta.get("config") or {}).get("mode", "fim")
                raw_files = meta.get("files", {})
                relative_files = {
                    k: os.path.basename(v)
                    for k, v in raw_files.items()
                }
                relative_files = {
                    **_discover_job_files(job_dir),
                    **relative_files,
                }

                _jobs[job_id] = JobState(
                    job_id=job_id,
                    mode=mode,
                    name=saved_name,
                    status="done",
                    progress=1.0,
                    logs=["[restored] Job history loaded from disk."],
                    result={"statistics": stats, "files": relative_files},
                )
            except Exception:
                pass  # Corrupt metadata — skip silently

        elif os.path.exists(config_path):
            mode = "fim"
            try:
                with open(config_path) as f:
                    mode = json.load(f).get("mode", "fim")
            except Exception:
                pass
            # Job started but never finished (server was killed mid-run)
            _jobs[job_id] = JobState(
                job_id=job_id,
                mode=mode,
                name=saved_name,
                status="error",
                progress=0.0,
                logs=["[restored] Job was interrupted by a server restart."],
                error="Job was interrupted by a server restart.",
            )


_restore_from_disk()
