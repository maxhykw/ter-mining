"""
Pydantic request/response schemas for the backend API.

These mirror the dataclasses in generator/config.py and are used
to validate incoming HTTP requests and serialize responses.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-schemas (mirror generator/config.py dataclasses)
# ---------------------------------------------------------------------------

class LLMConfigRequest(BaseModel):
    """LLM provider and domain settings sent by the frontend."""

    provider: Literal["openai", "deepseek", "gemini"] = "deepseek"
    domain: str = "grocery_store"
    generate_names: bool = True
    generate_patterns: bool = False
    num_patterns: int = Field(5, ge=1, le=20)
    print_patterns_with_names: bool = True


class LLMApiOverrideRequest(BaseModel):
    """Optional per-request overrides for the LLM API (key, URL, model)."""

    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None


class StatisticalConfigRequest(BaseModel):
    """Statistical distribution settings (power-law exponent, length model, seed)."""

    powerlaw_alpha: float = Field(2.0, ge=1.0, le=4.0)
    length_distribution: Literal[
        "negative_binomial", "geometric", "uniform", "power_law"
    ] = "negative_binomial"
    random_seed: Optional[int] = None


class GroundTruthPatternRequest(BaseModel):
    """A single planted FIM pattern with its target support."""

    itemset: List[int] = Field(..., min_length=1)
    target_support: float = Field(..., gt=0, le=1)


class GroundTruthHUIRequest(BaseModel):
    """A single planted HUIM pattern with its target utility."""

    itemset: List[int] = Field(..., min_length=1)
    target_utility: int = Field(..., gt=0)


class HUIMConfigRequest(BaseModel):
    """HUIM-specific settings: profit/quantity distributions and decoupling ratio."""

    profit_distribution: Literal["power_law", "uniform"] = "power_law"
    profit_range: List[int] = Field(default=[1, 100], min_length=2, max_length=2)
    quantity_distribution: Literal["uniform", "power_law"] = "uniform"
    quantity_range: List[int] = Field(default=[1, 5], min_length=2, max_length=2)
    min_utility_threshold: int = Field(500, gt=0)
    decouple_ratio: float = Field(0.30, ge=0.0, le=1.0)
    ground_truth_huis: List[GroundTruthHUIRequest] = []


# ---------------------------------------------------------------------------
# Main generate request
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    """
    Full generation request.  Accepted by POST /api/generate.
    Mirrors GeneratorConfig.from_dict() key names exactly so
    we can pass .model_dump() straight through.
    """

    dataset_name: Optional[str] = None          # human-readable label (not sent to generator)
    mode: Literal["fim", "huim"] = "fim"
    llm: LLMConfigRequest = Field(default_factory=LLMConfigRequest)
    num_transactions: int = Field(1000, ge=100, le=100000)
    num_items: int = Field(200, ge=20, le=5000)
    avg_length: float = Field(8.0, ge=2.0, le=30.0)
    density: float = Field(0.04, ge=0.001, le=0.4)
    groundtruth: List[GroundTruthPatternRequest] = []
    pattern_overlap: float = Field(0.0, ge=0.0, le=1.0)
    noise_ratio: float = Field(0.15, ge=0.0, le=1.0)
    statistical: StatisticalConfigRequest = Field(
        default_factory=StatisticalConfigRequest
    )
    huim: Optional[HUIMConfigRequest] = None
    llm_api: Optional[LLMApiOverrideRequest] = None
    # Extra flag: skip real LLM calls (useful for demos / CI)
    use_mock_llm: bool = False

    def to_config_dict(self, output_path: str) -> dict:
        """
        Produce a dict compatible with GeneratorConfig.from_dict().
        Sets output_path to the caller-supplied job directory.
        """
        d = self.model_dump(exclude={"use_mock_llm", "dataset_name"})
        if d.get("mode") == "huim" and d.get("huim"):
            min_util = d["huim"]["min_utility_threshold"]
            d["huim"]["ground_truth_huis"] = [
                {
                    **hui,
                    "target_utility": max(hui["target_utility"], min_util),
                }
                for hui in d["huim"].get("ground_truth_huis", [])
            ]
        d["output_path"] = output_path
        d["output_format"] = "spmf"
        return d


# ---------------------------------------------------------------------------
# Job status response
# ---------------------------------------------------------------------------

class GenerateResponse(BaseModel):
    """Response body for POST /api/generate — contains the new job ID."""

    job_id: str


class JobResult(BaseModel):
    """Populated result once a job completes successfully.

    Attributes:
        statistics: Key/value summary metrics (transactions, density, recall …).
        files: Map of file-key → basename; download via /api/download/{job_id}/{key}.
    """

    statistics: dict
    files: dict


class JobStatusResponse(BaseModel):
    """Full status snapshot returned by GET /api/jobs/{job_id}."""

    job_id: str
    mode: Literal["fim", "huim"] = "fim"
    name: Optional[str] = None
    status: Literal["pending", "running", "done", "error"]
    progress: float = 0.0
    logs: List[str] = []
    result: Optional[JobResult] = None
    error: Optional[str] = None
