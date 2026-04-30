"""
Per-job OFAT experiment runner.

For a given job, takes its config as the baseline, varies one parameter at
a time (OFAT principle), generates variant datasets with mock-LLM, runs
real SPMF on them, and writes ``{job_dir}/dataset_ofat_results.json``.

HUIM design notes
-----------------
HUIM was previously unrunnable end-to-end because of two compounding
costs that scale with the number of variants (≈17 for the four-dim
HUIM sweep):

1. **Dataset generation per variant.** ``generate_dataset`` runs the
   semantic engine, the assembler, *and* a full Step 1+2+3 validator
   sweep (which itself shells out to SPMF). On the user's real base
   config that's tens of seconds × 17 = many minutes before we even
   start mining. Two mitigations:

   - Cap the OFAT dataset to ``OFAT_HUIM_TXNS / OFAT_HUIM_ITEMS``
     regardless of the base config. OFAT studies trends, not absolute
     numbers — a small dataset gives the same shape curves orders of
     magnitude faster.
   - Monkey-patch ``generator.generate._run_validation`` to a no-op
     while OFAT is running. The validator is for the user's primary
     dataset, not for these throwaway variants.

2. **SPMF combinatorial explosion** under low δ on dense data:
   HUI-Miner can return 10M+ HUIs. The default ``run_huim`` parser
   eagerly builds ``list[dict]`` (2–4 GB) before returning. We invoke
   SPMF directly with a small heap, a tight timeout, and stream-parse
   the output file once with O(|GT|) state.

Recall against LLM-generated planted itemsets
---------------------------------------------
When the user does not supply ``huim.ground_truth_huis`` manually,
patterns come from the LLM, which only emits FIM-shape patterns
(``{itemset, target_support}``) and assigns them to
``config.groundtruth``. ``generate_dataset`` writes the post-mutation
config to ``{base_path}_metadata.json``, so we recover planted
itemsets from that file — preferring ``huim.ground_truth_huis`` (manual)
and falling back to ``groundtruth`` (LLM).
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from generator.generate import generate_dataset
from generator.utils.spmf_runner import SPMFRunner, check_spmf_available

# ---------------------------------------------------------------------------
# OFAT dimension definitions
# ---------------------------------------------------------------------------

FIM_DIMENSIONS: Dict[str, Dict] = {
    "density":    {"values": [0.01, 0.05, 0.10, 0.20, 0.40], "label": "Density ρ"},
    "size":       {"values": [100, 300, 500, 1000, 2000],     "label": "Size |D|"},
    "avg_length": {"values": [3, 5, 8, 15, 25],               "label": "Avg Length l̄"},
    "noise":      {"values": [0.0, 0.1, 0.2, 0.4, 0.6],       "label": "Noise η"},
}

# HUIM dims — TER_DS Step 4 spec.
HUIM_DIMENSIONS: Dict[str, Dict] = {
    "utility_threshold": {
        "values": [0.001, 0.005, 0.01, 0.02, 0.05],
        "label":  "Utility Threshold δ (fraction of total TU)",
        "mode":   "fraction",
    },
    "profit_variance": {
        "values": ["uniform", "power_law", "concentrated"],
        "label":  "Profit Distribution",
    },
    "max_quantity": {
        "values": [2, 5, 10, 20, 50],
        "label":  "Max Quantity Q_max",
    },
    "decouple_ratio": {
        "values": [0.0, 0.10, 0.25, 0.50],
        "label":  "Decoupling Ratio rᵤ",
    },
}

FIM_ALGORITHMS    = ["fpgrowth", "eclat"]
HUIM_ALGORITHMS   = ["hui_miner"]
SUPPORT_THRESHOLDS = [0.05, 0.10, 0.20]

# ── OFAT HUIM dataset caps ────────────────────────────────────────────────
# Override the user's base sizes so the 17-variant sweep stays minutes-bounded.
# These are big enough to surface trend differences across dimensions without
# triggering combinatorial blow-up under low δ.
OFAT_HUIM_TXNS        = 300
OFAT_HUIM_ITEMS       = 80
OFAT_HUIM_AVG_LENGTH  = 6.0

# ── HUIM threshold derivation ─────────────────────────────────────────────
HUIM_THRESHOLD_FRACTION    = 0.005   # 0.5% of total TU for non-δ-sweep dims
HUIM_THRESHOLD_FLOOR       = 50      # constant-threshold floor
HUIM_THRESHOLD_FLOOR_SWEEP = 1       # δ-sweep floor (so 0.001 doesn't collapse)
HUIM_THRESHOLD_CEILING     = 1_000_000

# ── SPMF subprocess limits ────────────────────────────────────────────────
HUIM_SPMF_HEAP        = "512m"   # was 2g — OFAT variants are tiny
HUIM_SPMF_TIMEOUT_S   = 45       # 17 vars × 45s worst-case ≈ 13 min cap
HUIM_STREAM_LINE_CAP  = 200_000  # tens of M is degenerate; stop counting

# In-memory job-state store
_states: Dict[str, Dict] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_spmf_path() -> Optional[str]:
    """Return absolute path to spmf.jar if it exists, else None."""
    p = os.path.join(_ROOT, "lib", "spmf.jar")
    return p if os.path.exists(p) else None


def get_state(job_id: str) -> Optional[Dict]:
    """Return the OFAT state dict for *job_id*, or None if not started."""
    return _states.get(job_id)


def start(job_id: str, config_dict: dict, job_dir: str) -> None:
    """Launch OFAT experiments for *job_id* in a daemon thread."""
    with _lock:
        if job_id in _states and _states[job_id]["status"] == "running":
            return
        _states[job_id] = {"status": "running", "progress": 0.0, "error": None}

    t = threading.Thread(
        target=_run,
        args=(job_id, config_dict, job_dir),
        daemon=True,
        name=f"ofat-{job_id}",
    )
    t.start()


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _run(job_id: str, base_cfg: dict, job_dir: str) -> None:
    """Background thread target — runs the full OFAT sweep and writes JSON."""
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

        # OFAT variants are throwaway — disable the validator pipeline that
        # generate_dataset runs after each variant. Massive runtime saver.
        with _silenced_post_generation_validation():
            for dim_name, dim_info in dims.items():
                dim_rows: List[Dict] = []

                for val in dim_info["values"]:
                    variant_cfg = _make_variant(base_cfg, dim_name, val)
                    dataset_path, base_path = _generate_variant(
                        variant_cfg, ofat_dir, dim_name, val
                    )

                    if dataset_path is None:
                        placeholder_thr = (
                            SUPPORT_THRESHOLDS[0] if mode == "fim"
                            else float(HUIM_THRESHOLD_FLOOR)
                        )
                        for alg in algs:
                            alg_label = _alg_label(runner, alg, mode)
                            dim_rows.append(_null_row(
                                dim_name, val, alg_label, placeholder_thr,
                                error="dataset generation failed",
                            ))
                        done_steps += 1
                        _set_progress(job_id, done_steps / total_steps)
                        continue

                    if mode == "fim":
                        for alg in algs:
                            for thr in SUPPORT_THRESHOLDS:
                                dim_rows.append(_run_fim_variant(
                                    runner, dataset_path, variant_cfg,
                                    dim_name, val, alg, thr, base_path,
                                ))
                    else:
                        planted = _load_planted_itemsets(base_path)
                        if dim_name == "utility_threshold":
                            thr = _pick_huim_threshold(
                                dataset_path, fraction=float(val), sweep=True,
                            )
                        else:
                            thr = _pick_huim_threshold(dataset_path)
                        for alg in algs:
                            dim_rows.append(_run_huim_variant(
                                runner, dataset_path, planted, thr, alg,
                                dim_name, val,
                            ))

                    done_steps += 1
                    _set_progress(job_id, done_steps / total_steps)

                results[dim_name] = dim_rows

        out = {
            "job_id":     job_id,
            "mode":       mode,
            "status":     "done",
            "dimensions": results,
        }
        with open(os.path.join(job_dir, "dataset_ofat_results.json"), "w") as f:
            json.dump(out, f, indent=2)

        with _lock:
            _states[job_id] = {"status": "done", "progress": 1.0, "error": None}

    except Exception as exc:
        _fail(job_id, str(exc))


# ---------------------------------------------------------------------------
# Validation bypass
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _silenced_post_generation_validation():
    """Temporarily replace ``generator.generate._run_validation`` with a no-op.

    The validator runs Step 1+2+3 (including SPMF subprocesses for ground-
    truth recall) after every dataset generation. For OFAT throwaway
    variants that's pure overhead — the user's primary dataset has already
    been validated independently.
    """
    import generator.generate as _gen
    saved = getattr(_gen, "_run_validation", None)
    if saved is None:
        yield
        return
    _gen._run_validation = lambda *_a, **_kw: None
    try:
        yield
    finally:
        _gen._run_validation = saved


# ---------------------------------------------------------------------------
# Variant config builder
# ---------------------------------------------------------------------------

def _make_variant(base: dict, dimension: str, value: Any) -> dict:
    """Build a variant config by overriding one OFAT dimension.

    HUIM variants additionally clamp ``num_transactions / num_items /
    avg_length`` to the OFAT caps so generation finishes in seconds even
    when the user's base config is huge.
    """
    cfg = copy.deepcopy(base)
    cfg["llm"] = {**cfg.get("llm", {}), "generate_names": False}

    if cfg.get("mode") == "huim":
        cfg["num_transactions"] = OFAT_HUIM_TXNS
        cfg["num_items"]        = OFAT_HUIM_ITEMS
        cfg["avg_length"]       = OFAT_HUIM_AVG_LENGTH

    # FIM dims
    if dimension == "density":
        cfg["density"] = value
    elif dimension == "size":
        cfg["num_transactions"] = int(value)
    elif dimension == "avg_length":
        cfg["avg_length"] = float(value)
    elif dimension == "noise":
        cfg["noise_ratio"] = float(value)

    # HUIM dims
    elif dimension == "utility_threshold":
        # mining-time only; dataset is unchanged
        pass
    elif dimension == "profit_variance":
        cfg.setdefault("huim", {})["profit_distribution"] = str(value)
    elif dimension == "max_quantity":
        hi = int(value)
        cfg.setdefault("huim", {})["quantity_range"] = [1, hi]
    elif dimension == "decouple_ratio":
        cfg.setdefault("huim", {})["decouple_ratio"] = float(value)

    return cfg


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def _generate_variant(
    cfg: dict,
    ofat_dir: str,
    dimension: str,
    value: Any,
) -> Tuple[Optional[str], Optional[str]]:
    """Generate one variant dataset.

    Returns ``(dataset_path, base_path)`` or ``(None, None)`` on failure.
    ``base_path`` is the prefix passed to ``generate_dataset`` (no
    extension); used by the caller to find ``_metadata.json`` etc.

    The ``utility_threshold`` HUIM dim is mining-time-only — all five
    values share one generated dataset under ``utility_threshold/shared/``.
    """
    val_str = "shared" if dimension == "utility_threshold" else str(value).replace(".", "_")
    variant_dir = os.path.join(ofat_dir, dimension, val_str)
    os.makedirs(variant_dir, exist_ok=True)

    base_path    = os.path.join(variant_dir, "dataset")
    dataset_file = base_path + ".dat"
    if os.path.exists(dataset_file):
        return dataset_file, base_path

    cfg_path = os.path.join(variant_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    try:
        generate_dataset(
            config_path=cfg_path,
            api_keys_path=None,
            use_mock_llm=True,
            output_prefix=base_path,
            verbose=False,
        )
    except Exception:
        return None, None

    return (dataset_file if os.path.exists(dataset_file) else None,
            base_path if os.path.exists(dataset_file) else None)


# ---------------------------------------------------------------------------
# Planted-itemset recovery (HUIM)
# ---------------------------------------------------------------------------

def _load_planted_itemsets(base_path: Optional[str]) -> List[FrozenSet[int]]:
    """Recover planted-pattern itemsets from generation artifacts.

    Order of preference:
      1. ``{base_path}_groundtruth.json`` — written when the user supplied
         ``huim.ground_truth_huis`` manually (has utility annotations).
      2. ``{base_path}_metadata.json`` → ``config.huim.ground_truth_huis``.
      3. ``{base_path}_metadata.json`` → ``config.groundtruth`` —
         this is the LLM path: the LLM emits FIM-shape patterns and
         generate.py assigns them here regardless of mode.

    Returns an empty list when none of the above are populated, in which
    case recall stays None and the chart renders "N/A".
    """
    if not base_path:
        return []
    out: List[FrozenSet[int]] = []

    gt_path = f"{base_path}_groundtruth.json"
    if os.path.exists(gt_path):
        try:
            with open(gt_path) as f:
                doc = json.load(f)
            for h in doc.get("huis", []):
                items = h.get("itemset")
                if items:
                    out.append(frozenset(int(x) for x in items))
        except (OSError, ValueError, TypeError):
            pass
    if out:
        return out

    meta_path = f"{base_path}_metadata.json"
    if not os.path.exists(meta_path):
        return out
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return out
    cfg = meta.get("config") or {}

    huim_gts = (cfg.get("huim") or {}).get("ground_truth_huis") or []
    for h in huim_gts:
        items = h.get("itemset")
        if items:
            out.append(frozenset(int(x) for x in items))
    if out:
        return out

    for p in cfg.get("groundtruth") or []:
        items = p.get("itemset")
        if items:
            out.append(frozenset(int(x) for x in items))
    return out


def _load_fim_planted_patterns(
    base_path: Optional[str],
    cfg: Optional[dict] = None,
) -> List[FrozenSet[int]]:
    """Recover FIM planted patterns from generated artifacts or config.

    OFAT variant configs may start without manual ``groundtruth`` because the
    primary job asked the LLM to generate patterns. ``generate_dataset`` writes
    those post-generation patterns to ``_groundtruth.json`` and metadata, so
    recall must read the generated artifacts rather than only the pre-run cfg.
    """
    out: List[FrozenSet[int]] = []

    if base_path:
        gt_path = f"{base_path}_groundtruth.json"
        if os.path.exists(gt_path):
            try:
                with open(gt_path) as f:
                    doc = json.load(f)
                for p in doc.get("patterns", []):
                    items = p.get("itemset")
                    if items:
                        out.append(frozenset(int(x) for x in items))
            except (OSError, ValueError, TypeError):
                pass
        if out:
            return out

        meta_path = f"{base_path}_metadata.json"
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                cfg = meta.get("config") or cfg
            except (OSError, ValueError, TypeError):
                pass

    for p in (cfg or {}).get("groundtruth") or []:
        items = p.get("itemset")
        if items:
            out.append(frozenset(int(x) for x in items))
    return out


# ---------------------------------------------------------------------------
# HUIM threshold derivation
# ---------------------------------------------------------------------------

def _pick_huim_threshold(
    dataset_path: str,
    fraction: float = HUIM_THRESHOLD_FRACTION,
    sweep: bool = False,
) -> float:
    """Derive an absolute δ from the variant dataset itself.

    Reads the middle ``:TU:`` field of every line in the SPMF HUIM file,
    sums them, and returns ``fraction × total_TU`` clamped to
    ``[floor, ceiling]``. ``sweep=True`` uses a far lower floor so the
    smallest fractions in the δ sweep don't all collapse onto the
    constant-path floor.
    """
    floor = HUIM_THRESHOLD_FLOOR_SWEEP if sweep else HUIM_THRESHOLD_FLOOR
    total_tu = 0
    n = 0
    try:
        with open(dataset_path, "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) >= 2:
                    try:
                        total_tu += int(parts[1].strip())
                        n += 1
                    except ValueError:
                        pass
    except OSError:
        return float(floor)
    if n == 0:
        return float(floor)
    raw = int(total_tu * fraction)
    return float(max(floor, min(raw, HUIM_THRESHOLD_CEILING)))


# ---------------------------------------------------------------------------
# SPMF execution
# ---------------------------------------------------------------------------

_RUNTIME_RE = re.compile(r"Total time\s*~?\s*(\d+(?:\.\d+)?)\s*ms")


def _alg_label(runner: SPMFRunner, algorithm: str, mode: str) -> str:
    if mode == "fim":
        return runner.FIM_ALGORITHMS.get(algorithm, algorithm)
    return runner.HUIM_ALGORITHMS.get(algorithm, algorithm)


def _run_fim_variant(
    runner: SPMFRunner,
    dataset_path: str,
    cfg: dict,
    dimension: str,
    value: Any,
    algorithm: str,
    threshold: float,
    base_path: Optional[str] = None,
) -> Dict:
    """Run one FIM SPMF variant and return a result row."""
    alg_label = _alg_label(runner, algorithm, "fim")
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        out_path = tmp.name
    try:
        t0 = time.time()
        res = runner.run_fim(dataset_path, threshold, algorithm, out_path)
        elapsed_ms = (time.time() - t0) * 1000
        if not res["success"]:
            return _null_row(
                dimension, value, alg_label, threshold,
                error=res.get("error") or "SPMF run failed",
            )
        return {
            "dimension":         dimension,
            "value":             value,
            "algorithm":         alg_label,
            "support_threshold": threshold,
            "runtime_ms":        round(res.get("runtime_ms") or elapsed_ms, 2),
            "num_patterns":      res.get("num_patterns", 0),
            "recall":            _round_or_none(_compute_fim_recall(
                res,
                _load_fim_planted_patterns(base_path, cfg),
            )),
            "capped":            False,
        }
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def _run_huim_variant(
    runner: SPMFRunner,
    dataset_path: str,
    planted: List[FrozenSet[int]],
    threshold: float,
    algorithm: str,
    dimension: str,
    value: Any,
) -> Dict:
    """Run one HUIM SPMF variant via direct subprocess + streaming parse."""
    alg_label = _alg_label(runner, algorithm, "huim")
    if algorithm not in runner.HUIM_ALGORITHMS:
        return _null_row(
            dimension, value, alg_label, threshold,
            error=f"Unknown HUIM algorithm: {algorithm}",
        )

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        out_path = tmp.name

    try:
        cmd = [
            "java", f"-Xmx{HUIM_SPMF_HEAP}",
            "-jar", os.path.abspath(runner.spmf_jar),
            "run", runner.HUIM_ALGORITHMS[algorithm],
            os.path.abspath(dataset_path), os.path.abspath(out_path),
            str(int(threshold)),
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=HUIM_SPMF_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return _null_row(
                dimension, value, alg_label, threshold,
                error=f"SPMF timeout after {HUIM_SPMF_TIMEOUT_S}s "
                      f"(δ={int(threshold)} likely too low)",
            )
        wall_ms = (time.time() - t0) * 1000

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:500]
            return _null_row(
                dimension, value, alg_label, threshold,
                error=err or "SPMF run failed",
            )

        m = _RUNTIME_RE.search(proc.stdout or "")
        runtime_ms = float(m.group(1)) if m else wall_ms

        num_huis, found_count, capped = _stream_huim_output(out_path, planted)
        recall = (None if found_count is None
                  else found_count / max(1, len(planted)))

        return {
            "dimension":         dimension,
            "value":             value,
            "algorithm":         alg_label,
            "support_threshold": threshold,
            "runtime_ms":        round(runtime_ms, 2),
            "num_patterns":      num_huis,
            "recall":            _round_or_none(recall),
            "capped":            capped,
        }
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def _stream_huim_output(
    out_path: str,
    planted: List[FrozenSet[int]],
) -> Tuple[int, Optional[int], bool]:
    """Single-pass scan of an SPMF HUIM output file.

    Returns ``(num_huis, found_count, capped)``. ``found_count`` is None
    when ``planted`` is empty so the chart renders recall as N/A. The
    scan stops parsing once all planted itemsets have been found, but
    keeps incrementing the line count up to ``HUIM_STREAM_LINE_CAP`` so
    we still report a meaningful ``num_patterns``. ``capped`` is True
    when we hit the line cap and ``num_patterns`` is a lower bound.
    """
    if not os.path.exists(out_path):
        return 0, (None if not planted else 0), False

    target = set(planted)
    found: set = set()
    n = 0
    capped = False

    with open(out_path, "r") as f:
        for line in f:
            if "#UTIL:" not in line:
                continue
            n += 1
            if n > HUIM_STREAM_LINE_CAP:
                capped = True
                break
            if not target or len(found) == len(target):
                continue
            head = line.split("#", 1)[0].strip()
            if not head:
                continue
            try:
                items = frozenset(int(x) for x in head.split())
            except ValueError:
                continue
            if items in target:
                found.add(items)

    found_count = None if not target else len(found)
    return n, found_count, capped


# ---------------------------------------------------------------------------
# Recall / null-row helpers
# ---------------------------------------------------------------------------

def _compute_fim_recall(res: dict, planted: List[FrozenSet[int]]) -> Optional[float]:
    """FIM recall against planted patterns. None if no GT."""
    if not planted:
        return None
    mined = {frozenset(p["itemset"]) for p in res.get("patterns", [])}
    found = sum(1 for p in planted if p in mined)
    return found / len(planted)


def _round_or_none(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 4)


def _null_row(
    dimension: str,
    value: Any,
    algorithm: str,
    threshold: float,
    error: Optional[str] = None,
) -> Dict:
    """Result row for a failed run — all metrics None plus an error string."""
    return {
        "dimension":         dimension,
        "value":             value,
        "algorithm":         algorithm,
        "support_threshold": threshold,
        "runtime_ms":        None,
        "num_patterns":      None,
        "recall":            None,
        "capped":            False,
        "error":             error,
    }


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def _set_progress(job_id: str, pct: float) -> None:
    with _lock:
        if job_id in _states:
            _states[job_id]["progress"] = round(pct, 3)


def _fail(job_id: str, msg: str) -> None:
    with _lock:
        _states[job_id] = {"status": "error", "progress": 0.0, "error": msg}
