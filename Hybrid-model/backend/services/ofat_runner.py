"""
Per-job OFAT experiment runner.

For a given job, takes its config as the baseline, varies one parameter at a
time (OFAT principle), generates variant datasets with mock-LLM, runs real
SPMF algorithms on them, and saves the aggregated results alongside the job's
other output files.

Results file: {job_dir}/dataset_ofat_results.json
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from generator.generate import generate_dataset
from generator.utils.spmf_runner import SPMFRunner, check_spmf_available

# ---------------------------------------------------------------------------
# OFAT dimension definitions (values chosen to stay fast while showing trends)
# ---------------------------------------------------------------------------

FIM_DIMENSIONS: Dict[str, Dict] = {
    "density":    {"values": [0.01, 0.05, 0.10, 0.20, 0.40], "label": "Density ρ"},
    "size":       {"values": [100, 300, 500, 1000, 2000],     "label": "Size |D|"},
    "avg_length": {"values": [3, 5, 8, 15, 25],               "label": "Avg Length l̄"},
    "noise":      {"values": [0.0, 0.1, 0.2, 0.4, 0.6],       "label": "Noise η"},
}

HUIM_DIMENSIONS: Dict[str, Dict] = {
    "decouple_ratio": {"values": [0.0, 0.10, 0.25, 0.50],  "label": "Decoupling Ratio rᵤ"},
    "max_quantity":   {"values": [2, 5, 10, 20, 50],        "label": "Max Quantity Q_max"},
}

FIM_ALGORITHMS   = ["fpgrowth", "eclat"]
HUIM_ALGORITHMS  = ["hui_miner"]
SUPPORT_THRESHOLDS = [0.05, 0.10, 0.20]

# In-memory status store  {job_id: {"status": ..., "progress": ..., "error": ...}}
_states: Dict[str, Dict] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_spmf_path() -> Optional[str]:
    """Return the absolute path to spmf.jar if it exists, else None."""
    p = os.path.join(_ROOT, "lib", "spmf.jar")
    return p if os.path.exists(p) else None


def get_state(job_id: str) -> Optional[Dict]:
    """Return the in-memory OFAT state dict for *job_id*, or None if not started.

    Args:
        job_id: The job identifier.

    Returns:
        Dict with keys ``status``, ``progress``, ``error``, or None.
    """
    return _states.get(job_id)


def start(job_id: str, config_dict: dict, job_dir: str) -> None:
    """Launch OFAT experiments for *job_id* in a daemon thread."""
    with _lock:
        if job_id in _states and _states[job_id]["status"] == "running":
            return                          # already running
        _states[job_id] = {"status": "running", "progress": 0.0, "error": None}

    t = threading.Thread(
        target=_run,
        args=(job_id, config_dict, job_dir),
        daemon=True,
        name=f"ofat-{job_id}",
    )
    t.start()


# ---------------------------------------------------------------------------
# Internal runner
# ---------------------------------------------------------------------------

def _run(job_id: str, base_cfg: dict, job_dir: str) -> None:
    """Background thread target — runs OFAT experiments and writes results JSON.

    Args:
        job_id: Job identifier used for state tracking.
        base_cfg: Baseline generator config dict (from config.json).
        job_dir: Directory where output files for this job are stored.
    """
    try:
        spmf_path = get_spmf_path()
        if not spmf_path or not check_spmf_available(spmf_path):
            _fail(job_id, "SPMF not available (lib/spmf.jar missing or Java not found)")
            return

        runner = SPMFRunner(spmf_path)
        mode   = base_cfg.get("mode", "fim")
        dims   = FIM_DIMENSIONS if mode == "fim" else HUIM_DIMENSIONS
        algs   = FIM_ALGORITHMS  if mode == "fim" else HUIM_ALGORITHMS

        ofat_dir = os.path.join(job_dir, "ofat")
        os.makedirs(ofat_dir, exist_ok=True)

        results: Dict[str, List] = {}
        total_steps = sum(len(d["values"]) for d in dims.values())
        done_steps  = 0

        for dim_name, dim_info in dims.items():
            dim_rows: List[Dict] = []

            for val in dim_info["values"]:
                variant_cfg = _make_variant(base_cfg, dim_name, val)
                dataset_path = _generate_variant(
                    variant_cfg, ofat_dir, dim_name, val
                )

                if dataset_path is None:
                    # generation failed — record nulls and continue
                    for alg in algs:
                        for thr in SUPPORT_THRESHOLDS:
                            dim_rows.append(_null_row(dim_name, val, alg, thr))
                    done_steps += 1
                    _set_progress(job_id, done_steps / total_steps)
                    continue

                # Run SPMF for each algorithm × threshold
                for alg in algs:
                    for thr in SUPPORT_THRESHOLDS:
                        row = _run_spmf(
                            runner, dataset_path, variant_cfg,
                            dim_name, val, alg, thr, mode
                        )
                        dim_rows.append(row)

                done_steps += 1
                _set_progress(job_id, done_steps / total_steps)

            results[dim_name] = dim_rows

        # Save
        out = {
            "job_id":     job_id,
            "mode":       mode,
            "status":     "done",
            "dimensions": results,
        }
        out_path = os.path.join(job_dir, "dataset_ofat_results.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

        with _lock:
            _states[job_id] = {"status": "done", "progress": 1.0, "error": None}

    except Exception as exc:
        _fail(job_id, str(exc))


# ---------------------------------------------------------------------------
# Variant config builder
# ---------------------------------------------------------------------------

def _make_variant(base: dict, dimension: str, value: Any) -> dict:
    """Build a variant config by changing one OFAT dimension.

    Args:
        base: Baseline config dict to deep-copy.
        dimension: OFAT dimension key (e.g. ``"density"``, ``"size"``).
        value: New value to set for that dimension.

    Returns:
        A new config dict with the specified dimension overridden.
    """
    cfg = copy.deepcopy(base)
    cfg["llm"] = {**cfg.get("llm", {}), "generate_names": False}

    if dimension == "density":
        cfg["density"] = value
    elif dimension == "size":
        cfg["num_transactions"] = int(value)
    elif dimension == "avg_length":
        cfg["avg_length"] = float(value)
    elif dimension == "noise":
        cfg["noise_ratio"] = float(value)
    elif dimension == "decouple_ratio":
        cfg.setdefault("huim", {})["decouple_ratio"] = float(value)
    elif dimension == "max_quantity":
        hi = int(value)
        lo = min(1, hi)
        cfg.setdefault("huim", {})["quantity_range"] = [lo, hi]

    return cfg


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def _generate_variant(
    cfg: dict,
    ofat_dir: str,
    dimension: str,
    value: Any,
) -> Optional[str]:
    """Generate a variant dataset file, returning its path or None on failure.

    Results are cached: if the dataset file already exists from a previous run,
    it is reused without regenerating.

    Args:
        cfg: Variant config dict to use for generation.
        ofat_dir: Root directory for OFAT output files.
        dimension: Current OFAT dimension name (used to organise sub-directories).
        value: Current parameter value (used to name the sub-directory).

    Returns:
        Absolute path to the generated ``dataset.dat`` file, or None if
        generation fails.
    """
    val_str = str(value).replace(".", "_")
    variant_dir = os.path.join(ofat_dir, dimension, val_str)
    os.makedirs(variant_dir, exist_ok=True)

    dataset_file = os.path.join(variant_dir, "dataset.dat")
    if os.path.exists(dataset_file):
        return dataset_file          # cached from previous run

    cfg_path = os.path.join(variant_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    output_prefix = os.path.join(variant_dir, "dataset")
    try:
        generate_dataset(
            config_path=cfg_path,
            api_keys_path=None,
            use_mock_llm=True,
            output_prefix=output_prefix,
            verbose=False,
        )
        return dataset_file if os.path.exists(dataset_file) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# SPMF execution + recall
# ---------------------------------------------------------------------------

def _run_spmf(
    runner: SPMFRunner,
    dataset_path: str,
    cfg: dict,
    dimension: str,
    value: Any,
    algorithm: str,
    threshold: float,
    mode: str,
) -> Dict:
    """Run one SPMF algorithm on a variant dataset and return a result row.

    Args:
        runner: Configured SPMFRunner instance.
        dataset_path: Path to the ``.dat`` dataset file.
        cfg: Variant config dict (used to read ground-truth for recall).
        dimension: OFAT dimension name (stored in the output row).
        value: Current parameter value (stored in the output row).
        algorithm: SPMF algorithm key (e.g. ``"fpgrowth"``, ``"eclat"``).
        threshold: Minimum support / utility threshold.
        mode: ``"fim"`` or ``"huim"``.

    Returns:
        A result row dict with keys: ``dimension``, ``value``, ``algorithm``,
        ``support_threshold``, ``runtime_ms``, ``num_patterns``, ``recall``.
        Returns a null row on failure.
    """
    alg_label = runner.FIM_ALGORITHMS.get(algorithm, algorithm) if mode == "fim" \
        else runner.HUIM_ALGORITHMS.get(algorithm, algorithm)

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        out_path = tmp.name

    try:
        t0 = time.time()
        if mode == "fim":
            res = runner.run_fim(dataset_path, threshold, algorithm, out_path)
        else:
            min_util = cfg.get("huim", {}).get("min_utility_threshold", 500)
            res = runner.run_huim(dataset_path, min_util, algorithm, out_path)
        elapsed_ms = (time.time() - t0) * 1000

        if not res["success"]:
            return _null_row(dimension, value, alg_label, threshold)

        runtime_ms  = res.get("runtime_ms") or elapsed_ms
        num_patterns = res.get("num_patterns", res.get("num_huis", 0))

        # Recall against the base ground truth
        recall = _compute_recall(res, cfg, mode)

        return {
            "dimension":         dimension,
            "value":             value,
            "algorithm":         alg_label,
            "support_threshold": threshold,
            "runtime_ms":        round(runtime_ms, 2),
            "num_patterns":      num_patterns,
            "recall":            round(recall, 4),
        }
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def _compute_recall(res: dict, cfg: dict, mode: str) -> float:
    """Compute recall of planted patterns against mined results.

    Args:
        res: SPMF runner result dict containing ``"patterns"`` or ``"huis"``.
        cfg: Variant config dict containing ground-truth definitions.
        mode: ``"fim"`` or ``"huim"``.

    Returns:
        Recall as a float in [0, 1]. Returns 1.0 if no ground-truth is defined.
    """
    if mode == "fim":
        gt = cfg.get("groundtruth", [])
        if not gt:
            return 1.0
        mined = {frozenset(p["itemset"]) for p in res.get("patterns", [])}
        found = sum(1 for p in gt if frozenset(p["itemset"]) in mined)
        return found / len(gt)
    else:
        gt = cfg.get("huim", {}).get("ground_truth_huis", [])
        if not gt:
            return 1.0
        mined = {frozenset(p["itemset"]) for p in res.get("huis", [])}
        found = sum(1 for p in gt if frozenset(p["itemset"]) in mined)
        return found / len(gt)


def _null_row(dimension: str, value: Any, algorithm: str, threshold: float) -> Dict:
    """Return a result row with all metrics set to None (used when run fails).

    Args:
        dimension: OFAT dimension name.
        value: Parameter value that was being tested.
        algorithm: Algorithm name.
        threshold: Support threshold used.

    Returns:
        Result row dict with ``runtime_ms``, ``num_patterns``, and ``recall``
        all set to None.
    """
    return {
        "dimension":         dimension,
        "value":             value,
        "algorithm":         algorithm,
        "support_threshold": threshold,
        "runtime_ms":        None,
        "num_patterns":      None,
        "recall":            None,
    }


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def _set_progress(job_id: str, pct: float) -> None:
    """Update progress for a running OFAT job (thread-safe).

    Args:
        job_id: Job identifier.
        pct: Progress fraction in [0, 1].
    """
    with _lock:
        if job_id in _states:
            _states[job_id]["progress"] = round(pct, 3)


def _fail(job_id: str, msg: str) -> None:
    """Mark a job as failed with an error message (thread-safe).

    Args:
        job_id: Job identifier.
        msg: Human-readable error description.
    """
    with _lock:
        _states[job_id] = {"status": "error", "progress": 0.0, "error": msg}
