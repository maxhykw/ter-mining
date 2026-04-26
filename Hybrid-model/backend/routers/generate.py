"""
POST /api/generate  — submit a dataset generation job.
GET  /api/configs/examples — return built-in FIM/HUIM example configs.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from backend.schemas import GenerateRequest, GenerateResponse
from backend.services import job_manager

router = APIRouter()

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@router.post("/generate", response_model=GenerateResponse, status_code=202)
async def create_generate_job(request: GenerateRequest) -> GenerateResponse:
    """
    Submit a dataset generation job.

    Returns 202 Accepted with the job_id.
    Poll GET /api/jobs/{job_id} to check progress and retrieve results.
    """
    # HUIM mode requires the huim section
    if request.mode == "huim" and request.huim is None:
        raise HTTPException(
            status_code=422,
            detail="HUIM mode requires the 'huim' configuration section.",
        )

    # Build a temporary output directory path (job_manager will create it)
    # We don't know the job_id yet — job_manager assigns it — so we pass a
    # placeholder; job_manager overrides output_path itself.
    config_dict = request.to_config_dict(output_path="datasets/jobs/pending")
    llm_api_override = None
    if request.llm_api is not None:
        llm_api_override = request.llm_api.model_dump(exclude_none=True)

    job_id = job_manager.submit_job(
        config_dict=config_dict,
        use_mock_llm=request.use_mock_llm,
        llm_api_override=llm_api_override,
        name=request.dataset_name or None,
    )
    return GenerateResponse(job_id=job_id)


@router.get("/configs/examples")
async def get_example_configs() -> Dict[str, Any]:
    """
    Return the built-in FIM and HUIM example configurations.
    Useful for pre-filling the frontend form.
    """
    examples: Dict[str, Any] = {}
    for mode in ("fim", "huim"):
        path = os.path.join(_ROOT, "configs", f"config_{mode}_example.json")
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                examples[mode] = json.load(f)
        else:
            examples[mode] = {}
    return examples
