#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
validate.py — TER Synthetic Transactional Data Generation Validation
Implements Step 1/2/3/4 from the teacher doc.

Usage examples:
  # Single dataset validation (Step 1+2, no mining)
  python validate.py --config config_fim_minimal.json  --data dataset_fim_minimal.dat  --steps 1 2

  # Single dataset full validation incl. Step 3 mining (needs spmf.jar)
  python validate.py --config config_fim_minimal.json  --data dataset_fim_minimal.dat  --spmf ..\\spmf.jar --steps 1 2 3

  python validate.py --config config_huim_minimal.json --data dataset_huim_minimal.dat --spmf ..\\spmf.jar --steps 1 2 3

  # Validate different prompt modes (narrative, fewshot, iterative)
  python validate.py --config config_fim_narrative.json  --data dataset_fim_narrative.dat  --spmf ..\\spmf.jar --steps 1 2 3
  python validate.py --config config_fim_fewshot.json    --data dataset_fim_fewshot.dat    --spmf ..\\spmf.jar --steps 1 2 3
  python validate.py --config config_fim_iterative.json  --data dataset_fim_iterative.dat  --spmf ..\\spmf.jar --steps 1 2 3

  # Reproducibility check: pass multiple data files (same config)
  python validate.py --config config_fim_minimal.json --data run1.dat run2.dat run3.dat --steps 2

  # Step 4 OFAT: directory containing multiple runs (each subdir has config.json + dataset file)
  python validate.py --ofat-dir ..\\datasets\\fim\\density_series --ofat-param density --spmf ..\\spmf.jar --steps 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "configs"
DATASET_DIR = BASE_DIR / "datasets"
RUNS_DIR = BASE_DIR / "runs"

# -----------------------------
# Thresholds (teacher doc)
# -----------------------------
TH_D = 0.01   # |D| relative error < 1%
TH_I = 0.05   # |I| relative error < 5%
TH_L = 0.10   # avg length relative error < 10%
TH_RHO = 0.15 # density relative error < 15%

# Step 2 heuristics from doc
ALPHA_RANGE = (1.5, 3.0)    # power-law tail exponent target range (heuristic)
SKEW_MIN = 1.0              # right-skewed length distribution
TOP10_SHARE_MIN = 0.60      # top 10% items contribute >60% total utility (HUIM)
REPRO_CV_MAX = 0.10         # reproducibility: coefficient of variation < 10%

# Step 3
RECALL_MIN = 0.80
SUPPORT_TOL = 0.05          # |measured_support - target_support| < 0.05

# Step 4 pattern count thresholds (doc suggests thetas)
THETAS_DEFAULT = [0.05, 0.10, 0.20]
THETA_SWEEP_DEFAULT = [i / 100 for i in range(1, 51)]  # 0.01..0.50

# Try plotting if available
try:
    import matplotlib.pyplot as plt  # type: ignore
    HAS_PLOT = True
except Exception:
    HAS_PLOT = False


# -----------------------------
# Utilities
# -----------------------------
def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def resolve_input_path(raw: str, fallback_dir: Path) -> Path:
    """Resolve from cwd first, then fallback managed folder."""
    p = Path(raw)
    if p.exists():
        return p
    cand = fallback_dir / raw
    if cand.exists():
        return cand
    return p

def resolve_output_root(raw_outdir: str, cfg_path: Optional[Path], ofat_dir: str) -> Path:
    """Choose a structured output root under ./runs when outdir is not provided."""
    if raw_outdir:
        p = Path(raw_outdir)
        if p.is_absolute() or str(p.parent) not in ("", "."):
            return p
        return RUNS_DIR / p

    if ofat_dir:
        return RUNS_DIR / "validation" / f"ofat_{Path(ofat_dir).name}"

    if cfg_path is not None:
        cfg_stem = cfg_path.stem.replace("config_", "")
        return RUNS_DIR / "validation" / cfg_stem

    return RUNS_DIR / "validation" / "default"

def infer_mode(cfg: Dict[str, Any]) -> str:
    return "huim" if "huim" in cfg else "fim"

def rel_err(actual: float, target: float) -> float:
    if target == 0:
        return 0.0 if actual == 0 else 1.0
    return abs(actual - target) / abs(target)

def skewness(xs: Sequence[float]) -> float:
    """Population skewness: E[(X-mu)^3] / sigma^3"""
    n = len(xs)
    if n == 0:
        return 0.0
    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / n
    if var <= 1e-15:
        return 0.0
    sigma = math.sqrt(var)
    m3 = sum((x - mu) ** 3 for x in xs) / n
    return m3 / (sigma ** 3)

def ensure_outdir(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

def fmt_ok(x: bool) -> str:
    return "✅" if x else "❌"

def itemset_tuple(items: Sequence[int]) -> Tuple[int, ...]:
    return tuple(sorted(set(int(x) for x in items)))

def parse_itemset_from_line_prefix(line: str) -> Tuple[int, ...]:
    # For SPMF pattern output: "1 2 3 #SUP: 10" or "1 2 #UTIL: 500"
    parts = line.strip().split()
    items: List[int] = []
    for p in parts:
        if p.startswith("#"):
            break
        try:
            items.append(int(p))
        except ValueError:
            break
    return itemset_tuple(items)

# -----------------------------
# Dataset parsers
# -----------------------------
@dataclass
class ParsedDataset:
    txs: List[List[int]]              # transactions: sorted unique item IDs
    lengths: List[int]                # len per tx
    I_actual: int                     # number of distinct items in file
    D_actual: int                     # number of transactions
    avg_len: float                    # average length
    density: float                    # total_items / (D * I_requested)
    # HUIM extras
    tus: Optional[List[int]] = None   # total utility per tx if HUIM
    item_total_utility: Optional[Dict[int, int]] = None  # sum utility per item if HUIM


def parse_fim(path: Path, I_requested: int) -> ParsedDataset:
    txs: List[List[int]] = []
    all_items = set()
    total_items = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items = sorted(set(int(x) for x in line.split()))
        except ValueError:
            continue
        if not items:
            continue
        txs.append(items)
        total_items += len(items)
        all_items.update(items)

    D = len(txs)
    lengths = [len(t) for t in txs]
    avg_len = sum(lengths) / D if D else 0.0
    density = (total_items / (D * I_requested)) if (D and I_requested) else 0.0

    return ParsedDataset(
        txs=txs,
        lengths=lengths,
        I_actual=len(all_items),
        D_actual=D,
        avg_len=avg_len,
        density=density,
    )


def parse_huim(path: Path, I_requested: int) -> ParsedDataset:
    """
    SPMF HUIM format: items:TU:utils
    Example: "1 5 9:120:30 40 50"
    """
    txs: List[List[int]] = []
    tus: List[int] = []
    item_util: Dict[int, int] = {}
    all_items = set()
    total_items = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 3:
            continue
        items_part = parts[0].strip()
        tu_part = parts[1].strip()
        utils_part = parts[2].strip()

        try:
            items = [int(x) for x in items_part.split()] if items_part else []
            items = sorted(set(items))
            tu = int(tu_part)
            utils = [int(x) for x in utils_part.split()] if utils_part else []
        except ValueError:
            continue

        if not items:
            continue

        # utils count should match items count; if not, skip (format broken)
        if len(utils) != len(items):
            continue

        txs.append(items)
        tus.append(tu)
        total_items += len(items)
        all_items.update(items)

        for it, u in zip(items, utils):
            item_util[it] = item_util.get(it, 0) + u

    D = len(txs)
    lengths = [len(t) for t in txs]
    avg_len = sum(lengths) / D if D else 0.0
    density = (total_items / (D * I_requested)) if (D and I_requested) else 0.0

    return ParsedDataset(
        txs=txs,
        lengths=lengths,
        I_actual=len(all_items),
        D_actual=D,
        avg_len=avg_len,
        density=density,
        tus=tus,
        item_total_utility=item_util,
    )


# -----------------------------
# Support and utility computations (ground truth checks)
# -----------------------------
def contains_pattern(tx: Sequence[int], pattern: Sequence[int]) -> bool:
    s = set(tx)
    return all(i in s for i in pattern)

def support_of_pattern(txs: List[List[int]], pattern: Sequence[int]) -> float:
    if not txs:
        return 0.0
    c = sum(1 for t in txs if contains_pattern(t, pattern))
    return c / len(txs)

def compute_supports_per_item(txs: List[List[int]], I_requested: int) -> List[float]:
    """Return support for each item ID 1..I_requested (missing => 0)."""
    counts = [0] * (I_requested + 1)
    D = len(txs)
    for t in txs:
        for it in set(t):
            if 1 <= it <= I_requested:
                counts[it] += 1
    if D == 0:
        return [0.0] * (I_requested + 1)
    return [0.0] + [c / D for c in counts[1:]]

# -----------------------------
# Step 2: Power-law tail estimate (heuristic)
# -----------------------------
@dataclass
class PowerLawFit:
    alpha: float
    xmin: float
    n: int

def fit_powerlaw_tail_mle(values: Sequence[float], tail_quantile: float = 0.80) -> Optional[PowerLawFit]:
    """
    Heuristic tail fit for continuous power law using MLE:
      alpha = 1 + n / sum(log(x/xmin))
    Choose xmin as the tail_quantile (e.g., top 20% supports).

    Note:
    For small item universes (e.g., I=30), a fixed tail size >=10 can be too strict
    when using a high quantile (top 20% gives only ~6 points). We therefore relax the
    minimum tail size adaptively while keeping a floor of 5 points.
    """
    xs = [x for x in values if x > 0]
    if len(xs) < 8:
        return None

    xs_sorted = sorted(xs)

    n = len(xs_sorted)
    # Adaptive minimum tail size: large datasets keep 10, small datasets relax to >=5.
    min_tail_n = max(5, min(10, n // 2))
    q_idx = int(max(0, min(n - 1, math.floor(tail_quantile * (n - 1)))))
    # Ensure chosen quantile still leaves enough points in the tail.
    max_allowed_q_idx = n - min_tail_n
    q_idx = min(q_idx, max_allowed_q_idx)

    xmin = xs_sorted[q_idx]
    tail = [x for x in xs if x >= xmin]
    if len(tail) < min_tail_n:
        return None

    denom = sum(math.log(x / xmin) for x in tail if x >= xmin and x > 0)
    if denom <= 1e-12:
        return None
    alpha = 1.0 + (len(tail) / denom)
    return PowerLawFit(alpha=alpha, xmin=xmin, n=len(tail))

def plot_ccdf(values: Sequence[float], outpath: Path, title: str) -> None:
    if not HAS_PLOT:
        return
    xs = sorted([x for x in values if x > 0])
    if len(xs) < 2:
        return
    # CCDF: P(X >= x)
    n = len(xs)
    ccdf_x = []
    ccdf_y = []
    for i, x in enumerate(xs):
        # number >= x is (n - i)
        ccdf_x.append(x)
        ccdf_y.append((n - i) / n)

    plt.figure()
    plt.title(title)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("x")
    plt.ylabel("P(X ≥ x)")
    plt.plot(ccdf_x, ccdf_y)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_hist(values: Sequence[int], outpath: Path, title: str, xlabel: str) -> None:
    if not HAS_PLOT:
        return
    plt.figure()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.hist(values, bins=min(50, max(10, int(math.sqrt(len(values))))))  # simple rule
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

# -----------------------------
# SPMF integration (Step 3 / Step 4)
# -----------------------------
@dataclass
class SpmfResult:
    algo: str
    runtime_s: float
    output_file: Path
    patterns: List[Tuple[int, ...]]   # parsed itemsets only
    raw_lines: int                   # number of lines in output

def run_spmf(
    spmf_jar: Path,
    algo: str,
    input_path: Path,
    output_path: Path,
    params: List[str],
    java_cmd: str = "java",
) -> SpmfResult:
    """
    Run:
      java -jar spmf.jar run Algo input output param1 param2 ...
    """
    cmd = [java_cmd, "-jar", str(spmf_jar), "run", algo, str(input_path), str(output_path)] + params
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t1 = time.perf_counter()
    if p.returncode != 0:
        raise RuntimeError(f"SPMF failed ({algo}).\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")

    # parse output patterns
    patterns: List[Tuple[int, ...]] = []
    raw_lines = 0
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            it = parse_itemset_from_line_prefix(line)
            if it:
                patterns.append(it)

    return SpmfResult(algo=algo, runtime_s=(t1 - t0), output_file=output_path, patterns=patterns, raw_lines=raw_lines)

def mine_frequent_itemsets(
    spmf_jar: Path,
    input_path: Path,
    outdir: Path,
    theta: float,
    java_cmd: str = "java",
    prefer: Sequence[str] = ("FPGrowth_itemsets", "Eclat_bitset", "Apriori", "FPGrowth", "Eclat"),
) -> SpmfResult:
    ensure_outdir(outdir)
    out = outdir / f"fim_patterns_minsup_{theta:.3f}.txt"
    last_err = None
    for algo in prefer:
        try:
            # Many SPMF FIM algos accept relative minsup in [0,1]
            return run_spmf(spmf_jar, algo, input_path, out, [str(theta)], java_cmd=java_cmd)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"All FIM mining algos failed. Last error: {last_err}")

def mine_huis(
    spmf_jar: Path,
    input_path: Path,
    outdir: Path,
    delta: int,
    java_cmd: str = "java",
    prefer: Sequence[str] = ("HUI-Miner", "FHM", "HUIMiner", "EFIM"),
) -> SpmfResult:
    ensure_outdir(outdir)
    out = outdir / f"huim_patterns_minutil_{delta}.txt"
    last_err = None
    for algo in prefer:
        try:
            return run_spmf(spmf_jar, algo, input_path, out, [str(delta)], java_cmd=java_cmd)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"All HUIM mining algos failed. Last error: {last_err}")

# -----------------------------
# Step 1
# -----------------------------
def step1_structural(cfg: Dict[str, Any], datasets: List[ParsedDataset], profits_path: Optional[Path]) -> Tuple[bool, Dict[str, Any]]:
    """
    Step 1 for the first dataset (single dataset judgement),
    but also returns the actual measures.
    """
    mode = infer_mode(cfg)
    D_req = int(cfg["num_transactions"])
    I_req = int(cfg["num_items"])
    L_req = float(cfg["avg_length"])
    rho_req = float(cfg["density"])

    ds = datasets[0]
    D_act = ds.D_actual
    I_act = ds.I_actual
    L_act = ds.avg_len
    rho_act = ds.density

    err_D = rel_err(D_act, D_req)
    err_I = rel_err(I_act, I_req)
    err_L = rel_err(L_act, L_req)
    err_rho = rel_err(rho_act, rho_req)

    ok_D = err_D < TH_D
    ok_I = err_I < TH_I
    ok_L = err_L < TH_L
    ok_rho = err_rho < TH_RHO

    ok = ok_D and ok_I and ok_L and ok_rho

    extras: Dict[str, Any] = {}
    if mode == "huim":
        if ds.tus is None:
            ok = False
        else:
            extras["total_utility_uD"] = sum(ds.tus)

        # Profit table integrity
        if profits_path is None or not profits_path.exists():
            extras["profit_table_missing_count"] = "profits file not found"
            ok = False
        else:
            prof_ids = set()
            for line in profits_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        prof_ids.add(int(parts[0]))
                    except ValueError:
                        pass
            missing = [i for i in range(1, I_req + 1) if i not in prof_ids]
            extras["profit_table_missing_count"] = len(missing)
            if len(missing) != 0:
                ok = False

    report = {
        "mode": mode,
        "requested": {"D": D_req, "I": I_req, "avg_len": L_req, "density": rho_req},
        "actual": {"D": D_act, "I": I_act, "avg_len": L_act, "density": rho_act},
        "rel_error": {"D": err_D, "I": err_I, "avg_len": err_L, "density": err_rho},
        "thresholds": {"D": TH_D, "I": TH_I, "avg_len": TH_L, "density": TH_RHO},
        "pass": ok,
        "extras": extras,
    }
    return ok, report

# -----------------------------
# Step 2
# -----------------------------
def step2_statistical(cfg: Dict[str, Any], datasets: List[ParsedDataset], outdir: Path) -> Tuple[bool, Dict[str, Any]]:
    """
    Statistical checks.
    If multiple datasets provided, we also do reproducibility check (CV < 10%).
    """
    ensure_outdir(outdir)
    mode = infer_mode(cfg)
    I_req = int(cfg["num_items"])

    # Compute per-dataset metrics
    metrics = []
    for idx, ds in enumerate(datasets, 1):
        supports = compute_supports_per_item(ds.txs, I_req)[1:]  # 1..I
        fit = fit_powerlaw_tail_mle(supports, tail_quantile=0.80)
        alpha = fit.alpha if fit else float("nan")
        xmin = fit.xmin if fit else float("nan")
        sk = skewness([float(x) for x in ds.lengths])

        m: Dict[str, Any] = {
            "alpha": alpha,
            "xmin": xmin,
            "skewness": sk,
            "avg_len": ds.avg_len,
            "density": ds.density,
        }

        if mode == "huim":
            # Top 10% contribution of total utility by items
            if ds.item_total_utility is None:
                m["top10_utility_share"] = float("nan")
            else:
                util_items = sorted(ds.item_total_utility.items(), key=lambda kv: kv[1], reverse=True)
                total_u = sum(u for _, u in util_items)
                k = max(1, int(round(0.10 * I_req)))
                top_u = sum(u for _, u in util_items[:k])
                m["top10_utility_share"] = (top_u / total_u) if total_u > 0 else float("nan")

        metrics.append(m)

        # plots only for the first dataset
        if idx == 1:
            plot_ccdf(supports, outdir / "step2_item_support_ccdf.png", "Item support CCDF (log-log)")
            plot_hist(ds.lengths, outdir / "step2_tx_length_hist.png", "Transaction length histogram", "length")

            if mode == "huim" and ds.item_total_utility:
                # plot item utility contribution CCDF
                vals = [u for _, u in ds.item_total_utility.items() if u > 0]
                plot_ccdf(vals, outdir / "step2_item_total_utility_ccdf.png", "Per-item total utility CCDF (log-log)")

    # Pass/fail for the first dataset
    first = metrics[0]
    ok_alpha = (not math.isnan(first["alpha"])) and (ALPHA_RANGE[0] <= first["alpha"] <= ALPHA_RANGE[1])
    ok_skew = first["skewness"] > SKEW_MIN
    ok = ok_alpha and ok_skew

    ok_top10 = None
    if mode == "huim":
        top10 = first.get("top10_utility_share", float("nan"))
        ok_top10 = (not math.isnan(top10)) and (top10 >= TOP10_SHARE_MIN)
        ok = ok and bool(ok_top10)

    report: Dict[str, Any] = {
        "mode": mode,
        "first_dataset": first,
        "checks": {
            "alpha_in_range": {"range": ALPHA_RANGE, "pass": ok_alpha},
            "length_skewness_gt_1": {"min": SKEW_MIN, "pass": ok_skew},
        },
        "plots": [],
        "pass": ok,
        "all_runs_metrics": metrics,
    }

    if HAS_PLOT:
        report["plots"] = [str(p) for p in outdir.glob("step2_*.png")]

    if mode == "huim":
        report["checks"]["top10_utility_share"] = {
            "min": TOP10_SHARE_MIN,
            "value": first.get("top10_utility_share"),
            "pass": bool(ok_top10),
        }

    # Reproducibility (if multiple datasets provided)
    if len(datasets) >= 2:
        # compute CV for each metric
        keys = ["alpha", "skewness", "avg_len", "density"]
        if mode == "huim":
            keys.append("top10_utility_share")

        cv_table = {}
        ok_repro = True
        for k in keys:
            vals = [float(m[k]) for m in metrics if not math.isnan(float(m[k]))]
            if len(vals) < 2:
                cv_table[k] = {"cv": float("nan"), "pass": False}
                ok_repro = False
                continue
            mean = sum(vals) / len(vals)
            stdev = statistics.pstdev(vals)
            cv = (stdev / mean) if abs(mean) > 1e-12 else float("inf")
            cv_table[k] = {"mean": mean, "stdev": stdev, "cv": cv, "pass": cv < REPRO_CV_MAX}
            ok_repro = ok_repro and (cv < REPRO_CV_MAX)

        report["reproducibility"] = {"cv_max": REPRO_CV_MAX, "table": cv_table, "pass": ok_repro}
        # Step 2 says reproducibility is required; if you pass multiple runs, enforce it
        report["pass"] = report["pass"] and ok_repro

    return report["pass"], report

# -----------------------------
# Step 3
# -----------------------------
def step3_ground_truth(
    cfg: Dict[str, Any],
    dataset_path: Path,
    ds: ParsedDataset,
    outdir: Path,
    spmf_jar: Path,
    java_cmd: str = "java",
    sweep: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Ground-truth validation using SPMF.
    """
    ensure_outdir(outdir)
    mode = infer_mode(cfg)

    report: Dict[str, Any] = {"mode": mode, "pass": True, "fim": {}, "huim": {}}

    if mode == "fim":
        gt = cfg.get("ground_truth", [])
        patterns = [itemset_tuple(p["itemset"]) for p in gt]
        targets = [float(p["target_support"]) for p in gt] if gt else []
        if not gt:
            report["fim"]["note"] = "No ground_truth in config; Step 3 cannot compute recall."
            return False, report

        theta = max(0.0, min(1.0, (min(targets) - 0.05)))
        # Mine frequent itemsets at theta
        mined = mine_frequent_itemsets(spmf_jar, dataset_path, outdir, theta, java_cmd=java_cmd)
        mined_set = set(mined.patterns)

        # Support accuracy check (measured directly from dataset)
        sup_rows = []
        ok_sup = True
        for p in gt:
            it = itemset_tuple(p["itemset"])
            tgt = float(p["target_support"])
            meas = support_of_pattern(ds.txs, it)
            sup_rows.append({"itemset": list(it), "target_support": tgt, "measured_support": meas, "abs_diff": abs(meas - tgt)})
            ok_sup = ok_sup and (abs(meas - tgt) < SUPPORT_TOL)

        # Recall@P in mined patterns
        found = sum(1 for it in patterns if it in mined_set)
        recall = found / len(patterns) if patterns else 0.0
        ok_recall = recall >= RECALL_MIN

        report["fim"].update({
            "theta_used": theta,
            "mining_algo": mined.algo,
            "runtime_s": mined.runtime_s,
            "mined_patterns_count": len(mined.patterns),
            "planted_support_check": {"tol": SUPPORT_TOL, "pass": ok_sup, "rows": sup_rows},
            "recall_at_theta": {"recall": recall, "min": RECALL_MIN, "pass": ok_recall, "found": found, "P": len(patterns)},
        })

        ok = ok_sup and ok_recall
        report["pass"] = report["pass"] and ok

        # Optional sweep theta 0.01..0.50: count patterns + recall curve
        if sweep:
            sweep_rows = []
            for th in THETA_SWEEP_DEFAULT:
                try:
                    mined2 = mine_frequent_itemsets(spmf_jar, dataset_path, outdir, th, java_cmd=java_cmd)
                    sset = set(mined2.patterns)
                    rec = sum(1 for it in patterns if it in sset) / len(patterns)
                    sweep_rows.append({"theta": th, "patterns": len(mined2.patterns), "runtime_s": mined2.runtime_s, "recall": rec})
                except Exception:
                    sweep_rows.append({"theta": th, "patterns": None, "runtime_s": None, "recall": None})

            csv_path = outdir / "step3_fim_theta_sweep.csv"
            csv_path.write_text(
                "theta,patterns,runtime_s,recall\n" +
                "\n".join(f"{r['theta']},{r['patterns']},{r['runtime_s']},{r['recall']}" for r in sweep_rows),
                encoding="utf-8"
            )
            report["fim"]["theta_sweep_csv"] = str(csv_path)

            if HAS_PLOT:
                xs = [r["theta"] for r in sweep_rows if r["patterns"] is not None]
                ys = [r["patterns"] for r in sweep_rows if r["patterns"] is not None]
                ys2 = [r["recall"] for r in sweep_rows if r["recall"] is not None]

                plt.figure()
                plt.title("FIM: #patterns vs theta")
                plt.xlabel("theta")
                plt.ylabel("#patterns")
                plt.plot(xs, ys)
                plt.tight_layout()
                p1 = outdir / "step3_fim_patterns_vs_theta.png"
                plt.savefig(p1); plt.close()

                plt.figure()
                plt.title("FIM: recall vs theta")
                plt.xlabel("theta")
                plt.ylabel("recall")
                plt.plot(xs, ys2)
                plt.tight_layout()
                p2 = outdir / "step3_fim_recall_vs_theta.png"
                plt.savefig(p2); plt.close()

                report["fim"]["theta_sweep_plots"] = [str(p1), str(p2)]

        return report["pass"], report

    # HUIM
    hu = cfg["huim"]
    delta = int(hu["min_utility_threshold"])
    gt_huis = hu.get("ground_truth_huis", [])
    planted = [itemset_tuple(h["itemset"]) for h in gt_huis]

    # Mine HUIs at delta
    mined_h = mine_huis(spmf_jar, dataset_path, outdir, delta, java_cmd=java_cmd)
    H = set(mined_h.patterns)

    # Recall of planted HUIs among mined HUIs
    found = sum(1 for it in planted if it in H)
    recall = found / len(planted) if planted else 0.0
    ok_recall = recall >= RECALL_MIN

    report["huim"].update({
        "delta_used": delta,
        "mining_algo": mined_h.algo,
        "runtime_s": mined_h.runtime_s,
        "mined_huis_count": len(mined_h.patterns),
        "recall": {"recall": recall, "min": RECALL_MIN, "pass": ok_recall, "found": found, "P": len(planted)},
    })

    # Decoupling 2x2 table
    theta = float(hu.get("freq_threshold", 0.10))
    mined_f = mine_frequent_itemsets(spmf_jar, dataset_path, outdir, theta, java_cmd=java_cmd)
    F = set(mined_f.patterns)

    A = len(H & F)
    B = len(H - F)  # HUIs that are NOT frequent (rare but profitable)
    C = len(F - H)  # frequent but NOT HUI (common but cheap)
    # D = neither (not enumerable)

    ok_decouple = (B > 0) and (C > 0)

    report["huim"]["decoupling_table"] = {
        "theta": theta,
        "A_HUI_and_frequent": A,
        "B_HUI_not_frequent": B,
        "C_frequent_not_HUI": C,
        "requirement": "B>0 and C>0",
        "pass": ok_decouple,
        "freq_algo": mined_f.algo,
        "freq_patterns_count": len(mined_f.patterns),
    }

    ok = ok_recall and ok_decouple
    report["pass"] = report["pass"] and ok
    return report["pass"], report


# -----------------------------
# Step 4 (OFAT)
# -----------------------------
@dataclass
class OfatCase:
    cfg_path: Path
    data_path: Path
    profits_path: Optional[Path]
    x_value: float

def discover_ofat_cases(ofat_dir: Path, param_name: str, data_name: str) -> List[OfatCase]:
    """
    Expect structure:
      ofat_dir/
        case1/
          config.json
          dataset.dat  (or name specified by --ofat-data-name)
          dataset_profits.txt (optional)
        case2/...
    x_value read from config[param_name] (supports nested like "huim.decouple_ratio").
    """
    cases: List[OfatCase] = []
    for sub in sorted([p for p in ofat_dir.iterdir() if p.is_dir()]):
        cfg_path = sub / "config.json"
        data_path = sub / data_name
        if not cfg_path.exists() or not data_path.exists():
            continue

        cfg = read_json(cfg_path)

        # nested param support
        cur: Any = cfg
        for key in param_name.split("."):
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                cur = None
                break
        if cur is None:
            continue
        try:
            x = float(cur)
        except Exception:
            continue

        profits = sub / (data_path.stem + "_profits.txt")
        profits_path = profits if profits.exists() else None

        cases.append(OfatCase(cfg_path=cfg_path, data_path=data_path, profits_path=profits_path, x_value=x))

    cases.sort(key=lambda c: c.x_value)
    return cases

def step4_ofat(
    ofat_dir: Path,
    param_name: str,
    data_name: str,
    outdir: Path,
    spmf_jar: Optional[Path],
    java_cmd: str = "java",
) -> Tuple[bool, Dict[str, Any]]:
    """
    Batch evaluation for OFAT series:
      - runtime
      - #patterns at theta in {0.05,0.10,0.20}
      - planted recall (if ground_truth available in each config)
    """
    ensure_outdir(outdir)
    cases = discover_ofat_cases(ofat_dir, param_name, data_name)
    if not cases:
        return False, {"pass": False, "error": f"No OFAT cases found in {ofat_dir}"}

    rows = []
    all_ok = True

    for c in cases:
        cfg = read_json(c.cfg_path)
        mode = infer_mode(cfg)
        I_req = int(cfg["num_items"])
        ds = parse_huim(c.data_path, I_req) if mode == "huim" else parse_fim(c.data_path, I_req)

        # Step1 + Step2 minimal per case
        ok1, rep1 = step1_structural(cfg, [ds], c.profits_path)
        ok2, rep2 = step2_statistical(cfg, [ds], outdir / f"case_{c.x_value:g}" / "step2")
        case_ok = ok1 and ok2

        # Mining metrics if spmf available
        mining_metrics = {}
        if spmf_jar is not None and spmf_jar.exists():
            try:
                if mode == "fim":
                    planted = [itemset_tuple(p["itemset"]) for p in cfg.get("ground_truth", [])]
                    for th in THETAS_DEFAULT:
                        m = mine_frequent_itemsets(spmf_jar, c.data_path, outdir / f"case_{c.x_value:g}" / "spmf", th, java_cmd=java_cmd)
                        sset = set(m.patterns)
                        rec = (sum(1 for it in planted if it in sset) / len(planted)) if planted else None
                        mining_metrics[f"patterns@{th}"] = len(m.patterns)
                        mining_metrics[f"runtime@{th}"] = m.runtime_s
                        mining_metrics[f"recall@{th}"] = rec
                else:
                    delta = int(cfg["huim"]["min_utility_threshold"])
                    planted = [itemset_tuple(h["itemset"]) for h in cfg["huim"].get("ground_truth_huis", [])]
                    m = mine_huis(spmf_jar, c.data_path, outdir / f"case_{c.x_value:g}" / "spmf", delta, java_cmd=java_cmd)
                    sset = set(m.patterns)
                    rec = (sum(1 for it in planted if it in sset) / len(planted)) if planted else None
                    mining_metrics["huis_count"] = len(m.patterns)
                    mining_metrics["runtime"] = m.runtime_s
                    mining_metrics["recall"] = rec
            except Exception:
                # don't kill OFAT sweep on one failure, mark as not ok
                case_ok = False

        all_ok = all_ok and case_ok

        row = {
            "x": c.x_value,
            "mode": mode,
            "step1_pass": ok1,
            "step2_pass": ok2,
            "alpha": rep2["first_dataset"].get("alpha"),
            "skewness": rep2["first_dataset"].get("skewness"),
            "avg_len": rep1["actual"]["avg_len"],
            "density": rep1["actual"]["density"],
        }
        if mode == "huim":
            row["top10_utility_share"] = rep2["first_dataset"].get("top10_utility_share")
        row.update(mining_metrics)
        rows.append(row)

    # Save CSV
    csv_path = outdir / "step4_ofat_results.csv"
    # collect all keys
    keys = sorted({k for r in rows for k in r.keys()})
    lines = [",".join(keys)]
    for r in rows:
        lines.append(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys))
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    # Plot some curves if possible
    plots = []
    if HAS_PLOT:
        xs = [r["x"] for r in rows]
        # runtime curves (try common fields)
        for field in ["runtime", "runtime@0.05", "runtime@0.1", "runtime@0.2"]:
            ys = [r.get(field) for r in rows]
            if any(y is not None for y in ys):
                plt.figure()
                plt.title(f"OFAT: {field} vs {param_name}")
                plt.xlabel(param_name)
                plt.ylabel(field)
                plt.plot(xs, [float(y) if y is not None else float("nan") for y in ys])
                plt.tight_layout()
                p = outdir / f"step4_{field}_vs_{param_name}.png"
                plt.savefig(p); plt.close()
                plots.append(str(p))

        # pattern count curves
        for field in ["huis_count", "patterns@0.05", "patterns@0.1", "patterns@0.2"]:
            ys = [r.get(field) for r in rows]
            if any(y is not None for y in ys):
                plt.figure()
                plt.title(f"OFAT: {field} vs {param_name}")
                plt.xlabel(param_name)
                plt.ylabel(field)
                plt.plot(xs, [float(y) if y is not None else float("nan") for y in ys])
                plt.tight_layout()
                p = outdir / f"step4_{field}_vs_{param_name}.png"
                plt.savefig(p); plt.close()
                plots.append(str(p))

        # recall curves
        for field in ["recall", "recall@0.05", "recall@0.1", "recall@0.2"]:
            ys = [r.get(field) for r in rows]
            if any(y is not None for y in ys):
                plt.figure()
                plt.title(f"OFAT: {field} vs {param_name}")
                plt.xlabel(param_name)
                plt.ylabel(field)
                plt.plot(xs, [float(y) if y is not None else float("nan") for y in ys])
                plt.tight_layout()
                p = outdir / f"step4_{field}_vs_{param_name}.png"
                plt.savefig(p); plt.close()
                plots.append(str(p))

    report = {
        "pass": all_ok,
        "ofat_dir": str(ofat_dir),
        "param_name": param_name,
        "cases": len(rows),
        "csv": str(csv_path),
        "plots": plots,
    }
    return all_ok, report

# -----------------------------
# Pretty printing
# -----------------------------
def print_step1(rep: Dict[str, Any]) -> None:
    print("=== Step 1 — Structural validation ===")
    req = rep["requested"]
    act = rep["actual"]
    err = rep["rel_error"]
    thr = rep["thresholds"]
    print("| Measure | Requested | Actual | Relative error | Acceptable | Pass |")
    print("|---|---:|---:|---:|---:|:---:|")
    print(f"| |D| | {req['D']} | {act['D']} | {err['D']:.4f} | < {thr['D']:.2f} | {fmt_ok(err['D'] < thr['D'])} |")
    print(f"| |I| | {req['I']} | {act['I']} | {err['I']:.4f} | < {thr['I']:.2f} | {fmt_ok(err['I'] < thr['I'])} |")
    print(f"| l̄ | {req['avg_len']:.2f} | {act['avg_len']:.2f} | {err['avg_len']:.4f} | < {thr['avg_len']:.2f} | {fmt_ok(err['avg_len'] < thr['avg_len'])} |")
    print(f"| ρ | {req['density']:.4f} | {act['density']:.4f} | {err['density']:.4f} | < {thr['density']:.2f} | {fmt_ok(err['density'] < thr['density'])} |")
    if rep["mode"] == "huim":
        extras = rep.get("extras", {})
        print(f"* Total utility u(D): {extras.get('total_utility_uD')}")
        print(f"* Profit table missing count: {extras.get('profit_table_missing_count')}")
    print("RESULT:", "PASS ✅" if rep["pass"] else "FAIL ❌")
    print()

def print_step2(rep: Dict[str, Any]) -> None:
    print("=== Step 2 — Statistical validation ===")
    fd = rep["first_dataset"]
    alpha = fd.get("alpha")
    xmin = fd.get("xmin")
    sk = fd.get("skewness")
    print(f"* Estimated tail alpha (heuristic MLE): {alpha}  (xmin={xmin})  target range {ALPHA_RANGE}")
    print(f"* Tx length skewness: {sk}  (must be > {SKEW_MIN})")
    if rep["mode"] == "huim":
        print(f"* Top10 item utility share: {fd.get('top10_utility_share')}  (must be >= {TOP10_SHARE_MIN})")
    if "reproducibility" in rep:
        print("* Reproducibility (CV < 10%):", "PASS ✅" if rep["reproducibility"]["pass"] else "FAIL ❌")
        for k, v in rep["reproducibility"]["table"].items():
            print(f"  - {k}: cv={v.get('cv')}, pass={v.get('pass')}")
    print("Plots:", rep.get("plots", []) if rep.get("plots") else "(matplotlib not available or no plots)")
    print("RESULT:", "PASS ✅" if rep["pass"] else "FAIL ❌")
    print()

def print_step3(rep: Dict[str, Any]) -> None:
    print("=== Step 3 — Ground-truth validation (SPMF) ===")
    mode = rep["mode"]
    if mode == "fim":
        fim = rep["fim"]
        print(f"* theta used: {fim.get('theta_used')}")
        print(f"* mining algo: {fim.get('mining_algo')} runtime={fim.get('runtime_s'):.3f}s patterns={fim.get('mined_patterns_count')}")
        sup = fim["planted_support_check"]
        print(f"* planted support abs diff < {SUPPORT_TOL}: {fmt_ok(sup['pass'])}")
        rec = fim["recall_at_theta"]
        print(f"* recall >= {RECALL_MIN}: recall={rec['recall']:.3f} {fmt_ok(rec['pass'])}")
        if "theta_sweep_csv" in fim:
            print(f"* theta sweep csv: {fim['theta_sweep_csv']}")
            if "theta_sweep_plots" in fim:
                print(f"* theta sweep plots: {fim['theta_sweep_plots']}")
    else:
        hu = rep["huim"]
        print(f"* delta used: {hu.get('delta_used')}")
        print(f"* mining algo: {hu.get('mining_algo')} runtime={hu.get('runtime_s'):.3f}s HUIs={hu.get('mined_huis_count')}")
        rec = hu["recall"]
        print(f"* HUI recall >= {RECALL_MIN}: recall={rec['recall']:.3f} {fmt_ok(rec['pass'])}")
        dec = hu["decoupling_table"]
        print(f"* Decoupling table @theta={dec['theta']}: A={dec['A_HUI_and_frequent']} B={dec['B_HUI_not_frequent']} C={dec['C_frequent_not_HUI']}  requirement(B>0,C>0) {fmt_ok(dec['pass'])}")
    print("RESULT:", "PASS ✅" if rep["pass"] else "FAIL ❌")
    print()

# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="Config JSON path (auto-searches ./configs).")
    ap.add_argument("--data", nargs="*", help="Dataset file path(s) (auto-searches ./datasets). If multiple, Step2 will do reproducibility check.")
    ap.add_argument("--profits", default="", help="HUIM profits table path. Default: <data_stem>_profits.txt")
    ap.add_argument("--spmf", default="", help="Path to spmf.jar for Step3/4 mining.")
    ap.add_argument("--java", default="java", help="Java command (default: java)")
    ap.add_argument("--outdir", default="", help="Output dir for reports/plots/csv (default: ./runs/validation/<mode>)")
    ap.add_argument("--steps", nargs="*", default=["1", "2", "3", "4"], help="Which steps to run: 1 2 3 4")
    # Step3 options
    ap.add_argument("--no-sweep", action="store_true", help="Disable theta sweep in Step3 for FIM.")
    # Step4 OFAT options
    ap.add_argument("--ofat-dir", default="", help="Directory containing OFAT cases (subdirs with config.json + dataset)")
    ap.add_argument("--ofat-param", default="", help="Param name for x-axis, e.g., density or huim.decouple_ratio")
    ap.add_argument("--ofat-data-name", default="dataset.dat", help="Dataset filename in each OFAT case directory")
    args = ap.parse_args()

    steps = set(args.steps)

    cfg_path_for_outdir = resolve_input_path(args.config, CONFIG_DIR) if args.config else None
    outdir = resolve_output_root(args.outdir, cfg_path_for_outdir, args.ofat_dir)

    ensure_outdir(outdir)

    # Step4 only mode
    if "4" in steps and args.ofat_dir:
        spmf_jar = resolve_input_path(args.spmf, BASE_DIR) if args.spmf else None
        if not args.ofat_param:
            print("[ERROR] --ofat-param is required for Step4 when --ofat-dir is set.", file=sys.stderr)
            raise SystemExit(2)
        ok4, rep4 = step4_ofat(
            ofat_dir=resolve_input_path(args.ofat_dir, BASE_DIR),
            param_name=args.ofat_param,
            data_name=args.ofat_data_name,
            outdir=outdir / "step4",
            spmf_jar=spmf_jar,
            java_cmd=args.java,
        )
        (outdir / "step4_report.json").write_text(json.dumps(rep4, indent=2), encoding="utf-8")
        print("=== Step 4 — OFAT experimental study ===")
        print(json.dumps(rep4, indent=2, ensure_ascii=False))
        raise SystemExit(0 if ok4 else 1)

    # Normal mode (Step1/2/3 on provided dataset)
    if not args.config or not args.data:
        print("[ERROR] Need --config and --data (unless using Step4 with --ofat-dir).", file=sys.stderr)
        raise SystemExit(2)

    cfg_path = resolve_input_path(args.config, CONFIG_DIR)
    cfg = read_json(cfg_path)
    mode = infer_mode(cfg)
    I_req = int(cfg["num_items"])

    data_paths = [resolve_input_path(p, DATASET_DIR) for p in args.data]
    datasets: List[ParsedDataset] = []
    for p in data_paths:
        if mode == "huim":
            datasets.append(parse_huim(p, I_req))
        else:
            datasets.append(parse_fim(p, I_req))

    profits_path = None
    if mode == "huim":
        if args.profits:
            profits_path = resolve_input_path(args.profits, DATASET_DIR)
        else:
            profits_path = data_paths[0].with_name(data_paths[0].stem + "_profits.txt")

    overall_ok = True
    full_report: Dict[str, Any] = {"mode": mode, "steps": {}}

    if "1" in steps:
        ok1, rep1 = step1_structural(cfg, datasets, profits_path)
        full_report["steps"]["1"] = rep1
        (outdir / "step1_report.json").write_text(json.dumps(rep1, indent=2), encoding="utf-8")
        print_step1(rep1)
        overall_ok = overall_ok and ok1

    if "2" in steps:
        ok2, rep2 = step2_statistical(cfg, datasets, outdir / "step2")
        full_report["steps"]["2"] = rep2
        (outdir / "step2_report.json").write_text(json.dumps(rep2, indent=2), encoding="utf-8")
        print_step2(rep2)
        overall_ok = overall_ok and ok2

    if "3" in steps:
        if not args.spmf:
            print("[WARN] Step3 requires --spmf path to spmf.jar. Skipping Step3.")
            full_report["steps"]["3"] = {"skipped": True, "reason": "missing --spmf"}
        else:
            spmf_jar = resolve_input_path(args.spmf, BASE_DIR)
            ok3, rep3 = step3_ground_truth(
                cfg=cfg,
                dataset_path=data_paths[0],
                ds=datasets[0],
                outdir=outdir / "step3",
                spmf_jar=spmf_jar,
                java_cmd=args.java,
                sweep=(not args.no_sweep),
            )
            full_report["steps"]["3"] = rep3
            (outdir / "step3_report.json").write_text(json.dumps(rep3, indent=2), encoding="utf-8")
            print_step3(rep3)
            overall_ok = overall_ok and ok3

    # Step4 in normal mode: skip unless --ofat-dir
    if "4" in steps and not args.ofat_dir:
        full_report["steps"]["4"] = {"skipped": True, "reason": "no --ofat-dir provided"}

    (outdir / "full_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("=== OVERALL RESULT ===", "PASS ✅" if overall_ok else "FAIL ❌")
    raise SystemExit(0 if overall_ok else 1)

if __name__ == "__main__":
    main()