from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from generator.config_loader import load_config
from validator.groundtruth_validator import compute_pattern_supports, compute_recall, groundtruth_table
from validator.huim_validator import (
    parse_huim_lines,
    profit_power_law_alpha,
    utility_distribution_summary,
    utility_frequency_decoupling_table,
)
from validator.statistical_validator import (
    item_supports,
    plot_support_loglog,
    plot_transaction_length_hist,
    statistical_summary,
)
from validator.structural_validator import structural_error_table, structural_metrics


def _fmt_float(value: float, digits: int = 4) -> str:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "nan"
    return f"{value:.{digits}f}"


def _fmt_threshold(threshold: float) -> str:
    return f"< {threshold:.2f}"


def _load_iteration_info(config: Dict[str, Any]) -> Dict[str, Any]:
    gt_path = Path(config["output"]["groundtruth_path"])
    max_iters = int(config["generation"].get("max_correction_iterations", 0))
    if not gt_path.exists():
        return {"used": None, "max": max_iters}

    try:
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
        diagnostics = payload.get("generation_diagnostics", {})
        used = diagnostics.get("iteration", None)
        if used is not None:
            used = int(used)
        return {"used": used, "max": max_iters}
    except Exception:
        return {"used": None, "max": max_iters}


def _load_generation_diagnostics(config: Dict[str, Any]) -> Dict[str, Any]:
    gt_path = Path(config["output"]["groundtruth_path"])
    if not gt_path.exists():
        return {}
    try:
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
        return payload.get("generation_diagnostics", {})
    except Exception:
        return {}


def _effective_thresholds(config: Dict[str, Any], generation_diag: Dict[str, Any]) -> Dict[str, Any]:
    validation = config.get("validation", {})
    pilot = generation_diag.get("pilot_calibration", {}) if isinstance(generation_diag, dict) else {}
    step4_diag = generation_diag.get("step_pass", {}).get("step4_huim", {}) if isinstance(generation_diag, dict) else {}

    alpha_range = pilot.get("support_alpha_range", validation.get("support_alpha_range", [1.5, 3.0]))
    skew_min = pilot.get("length_skewness_min", validation.get("length_skewness_min", 1.0))
    dec_target = step4_diag.get("target_decoupling_ratio", config.get("huim", {}).get("decoupling_ratio", 0.3))
    dec_tol = step4_diag.get("decoupling_tolerance", validation.get("decoupling_ratio_tolerance", 0.15))

    return {
        "support_alpha_range": alpha_range,
        "length_skewness_min": float(skew_min),
        "decoupling_ratio_target": float(dec_target),
        "decoupling_ratio_tolerance": float(dec_tol),
    }


def _print_validation_report(
    *,
    struct_table: pd.DataFrame,
    stat_summary: Dict[str, Any],
    iteration_info: Dict[str, Any],
    support_plot_path: Path,
    length_plot_path: Path,
    config: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> None:
    metric_thresholds = config["validation"].get(
        "structural_metric_tolerances",
        {
            "num_transactions": 0.01,
            "num_items": 0.05,
            "avg_length": 0.10,
            "density": 0.15,
        },
    )

    label_map = {
        "num_transactions": "|D|",
        "num_items": "|I|",
        "avg_length": "l̄",
        "density": "ρ",
    }

    rows = []
    for _, row in struct_table.iterrows():
        metric = str(row["metric"])
        rel_error = abs(float(row["relative_error"]))
        acceptable = float(metric_thresholds.get(metric, 0.10))
        passed = rel_error < acceptable
        rows.append(
            {
                "measure": label_map.get(metric, metric),
                "requested": float(row["target"]),
                "actual": float(row["observed"]),
                "relative_error": rel_error,
                "acceptable": acceptable,
                "pass": passed,
            }
        )

    structural_pass = all(r["pass"] for r in rows)

    alpha = float(stat_summary.get("support_alpha", float("nan")))
    skewness = float(stat_summary.get("length_skewness", float("nan")))
    alpha_range = thresholds.get("support_alpha_range", config["validation"].get("support_alpha_range", [1.5, 3.0]))
    skew_threshold = float(thresholds.get("length_skewness_min", config["validation"].get("length_skewness_min", 1.0)))

    alpha_pass = (
        not math.isnan(alpha)
        and len(alpha_range) == 2
        and float(alpha_range[0]) <= alpha <= float(alpha_range[1])
    )
    skew_pass = (not math.isnan(skewness)) and (skewness > skew_threshold)
    statistical_pass = alpha_pass and skew_pass

    print("=== Iteration info ===")
    used = iteration_info.get("used", None)
    max_iters = iteration_info.get("max", None)
    if used is None:
        print(f"* Iterations used: N/A (max configured: {max_iters})")
    else:
        print(f"* Iterations used: {used} / {max_iters}")
        if max_iters is not None and used >= max_iters:
            print("* Stop reason: max iterations reached (did not fully converge).")

    print("\n=== Step 1 — Structural validation ===")
    print("| Measure | Requested | Actual | Relative error | Acceptable | Pass |")
    print("|---|---:|---:|---:|---:|:---:|")
    for r in rows:
        print(
            f"| {r['measure']} | {_fmt_float(r['requested'])} | {_fmt_float(r['actual'])} | "
            f"{_fmt_float(r['relative_error'])} | {_fmt_threshold(r['acceptable'])} | {'✅' if r['pass'] else '❌'} |"
        )
    print(f"RESULT: {'PASS ✅' if structural_pass else 'FAIL ❌'}")

    print("\n=== Step 2 — Statistical validation ===")
    print(
        "* Estimated tail alpha (heuristic MLE): "
        f"{_fmt_float(alpha)}  (xmin=auto)  target range ({alpha_range[0]}, {alpha_range[1]})"
    )
    print(f"* Tx length skewness: {_fmt_float(skewness, 6)}  (must be > {skew_threshold})")
    print(f"Plots: ['{str(length_plot_path)}', '{str(support_plot_path)}']")
    print(f"RESULT: {'PASS ✅' if statistical_pass else 'FAIL ❌'}")


def _print_step3_groundtruth(
    *,
    gt_table: pd.DataFrame,
    recall: float,
    config: Dict[str, Any],
) -> None:
    support_tol = float(config["validation"].get("support_tolerance", 0.05))
    recall_min = float(config["validation"].get("groundtruth_recall_min", 1.0))
    step3_pass = recall >= recall_min

    print("\n=== Step 3 — Ground-truth validation ===")
    print("| Pattern | Target support | Measured support | Abs error | Pass |")
    print("|---|---:|---:|---:|:---:|")
    for _, row in gt_table.iterrows():
        abs_error = float(row["abs_error"])
        passed = abs_error <= support_tol
        print(
            f"| {row['pattern']} | {_fmt_float(float(row['target_support']))} | "
            f"{_fmt_float(float(row['measured_support']))} | {_fmt_float(abs_error)} | {'✅' if passed else '❌'} |"
        )

    print(f"* Recall: {_fmt_float(recall)}  (must be >= {_fmt_float(recall_min)})")
    print(f"RESULT: {'PASS ✅' if step3_pass else 'FAIL ❌'}")


def _print_step4_huim(
    *,
    mode: str,
    util_summary: Dict[str, float] | None,
    profit_alpha: float,
    decoupling_table: pd.DataFrame | None,
    config: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> None:
    print("\n=== Step 4 — HUIM decoupling validation ===")
    if mode != "huim":
        print("* FIM mode: Step 4 is not applicable.")
        print("RESULT: SKIPPED ⏭️")
        return

    if util_summary is None or decoupling_table is None:
        print("* HUIM artifacts missing.")
        print("RESULT: FAIL ❌")
        return

    profit_alpha_range = config["validation"].get("profit_alpha_range", [1.5, 3.5])
    support_threshold = float(config["validation"].get("support_threshold_for_decoupling", 0.05))
    utility_threshold = float(config["huim"].get("utility_threshold", 0.12))

    utility_pass = util_summary.get("mean", 0.0) > 0 and util_summary.get("std", 0.0) > 0
    alpha_pass = (
        not math.isnan(profit_alpha)
        and len(profit_alpha_range) == 2
        and float(profit_alpha_range[0]) <= profit_alpha <= float(profit_alpha_range[1])
    )

    freq_hui = int(
        decoupling_table.loc[
            (decoupling_table["frequency"] == "Frequent") & (decoupling_table["utility"] == "HUI"),
            "count",
        ].sum()
    )
    freq_not_hui = int(
        decoupling_table.loc[
            (decoupling_table["frequency"] == "Frequent") & (decoupling_table["utility"] == "Not HUI"),
            "count",
        ].sum()
    )
    not_freq_hui = int(
        decoupling_table.loc[
            (decoupling_table["frequency"] == "Not frequent") & (decoupling_table["utility"] == "HUI"),
            "count",
        ].sum()
    )
    not_freq_not_hui = int(
        decoupling_table.loc[
            (decoupling_table["frequency"] == "Not frequent") & (decoupling_table["utility"] == "Not HUI"),
            "count",
        ].sum()
    )
    total_items = max(1, freq_hui + freq_not_hui + not_freq_hui + not_freq_not_hui)
    observed_decoupling_ratio = not_freq_hui / total_items
    target_decoupling_ratio = float(thresholds.get("decoupling_ratio_target", config["huim"].get("decoupling_ratio", 0.3)))
    decoupling_tol = float(thresholds.get("decoupling_ratio_tolerance", config["validation"].get("decoupling_ratio_tolerance", 0.15)))
    decoupling_pass = abs(observed_decoupling_ratio - target_decoupling_ratio) <= decoupling_tol

    print(
        f"* Utility distribution: mean={_fmt_float(float(util_summary.get('mean', 0.0)))} "
        f"std={_fmt_float(float(util_summary.get('std', 0.0)))} "
        f"min={_fmt_float(float(util_summary.get('min', 0.0)))} "
        f"max={_fmt_float(float(util_summary.get('max', 0.0)))}"
    )
    print(
        f"* Profit alpha: {_fmt_float(profit_alpha)}  "
        f"target range ({profit_alpha_range[0]}, {profit_alpha_range[1]})"
    )
    print(
        f"* Decoupling ratio (Not frequent ∩ HUI): {_fmt_float(observed_decoupling_ratio)}  "
        f"target={_fmt_float(target_decoupling_ratio)} ± {_fmt_float(decoupling_tol)}"
    )
    print(
        f"* Thresholds used: support>={_fmt_float(support_threshold)} for frequent, "
        f"utility>={_fmt_float(utility_threshold)} for HUI"
    )
    print("| Frequency \\ Utility | HUI | Not HUI |")
    print("|---|---:|---:|")
    print(f"| Frequent | {freq_hui} | {freq_not_hui} |")
    print(f"| Not frequent | {not_freq_hui} | {not_freq_not_hui} |")

    step4_pass = bool(utility_pass and alpha_pass and decoupling_pass)
    print(f"RESULT: {'PASS ✅' if step4_pass else 'FAIL ❌'}")


def _read_fim_transactions(path: Path) -> List[List[int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    txs: List[List[int]] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if ":" in s:
            s = s.split(":", 1)[0]
        txs.append([int(tok) for tok in s.split()])
    return txs


def run_validation(config_path: str | Path) -> Dict[str, Any]:
    config = load_config(config_path)
    dataset_path = Path(config["output"]["processed_dataset_path"])
    if not dataset_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {dataset_path}")

    mode = config["mode"].lower()
    lines = dataset_path.read_text(encoding="utf-8").splitlines()

    if mode == "huim":
        transactions, transaction_utilities, _ = parse_huim_lines(lines)
    else:
        transactions = _read_fim_transactions(dataset_path)
        transaction_utilities = []

    struct_metrics = structural_metrics(transactions, num_items=int(config["structural"]["num_items"]))
    struct_table = structural_error_table(struct_metrics, config["structural"])

    stat_summary = statistical_summary(transactions)

    supports = compute_pattern_supports(transactions, config["ground_truth"]["patterns"])
    recall = compute_recall(
        config["ground_truth"]["target_support"],
        supports,
        tolerance=float(config["validation"].get("support_tolerance", 0.05)),
    )
    gt_table = groundtruth_table(config["ground_truth"]["target_support"], supports)

    figures_dir = Path("reports/figures")
    tables_dir = Path("reports/tables")
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    support_plot_path = figures_dir / f"{mode}_support_loglog.png"
    length_plot_path = figures_dir / f"{mode}_length_hist.png"
    plot_support_loglog(transactions, support_plot_path)
    plot_transaction_length_hist(transactions, length_plot_path)

    struct_table.to_csv(tables_dir / f"{mode}_structural_validation.csv", index=False)
    gt_table.to_csv(tables_dir / f"{mode}_groundtruth_validation.csv", index=False)
    pd.DataFrame([stat_summary]).to_csv(tables_dir / f"{mode}_statistical_summary.csv", index=False)

    iteration_info = _load_iteration_info(config)
    generation_diag = _load_generation_diagnostics(config)
    thresholds = _effective_thresholds(config, generation_diag)
    _print_validation_report(
        struct_table=struct_table,
        stat_summary=stat_summary,
        iteration_info=iteration_info,
        support_plot_path=support_plot_path,
        length_plot_path=length_plot_path,
        config=config,
        thresholds=thresholds,
    )

    _print_step3_groundtruth(
        gt_table=gt_table,
        recall=recall,
        config=config,
    )

    payload: Dict[str, Any] = {
        "mode": mode,
        "structural": struct_metrics,
        "statistical": stat_summary,
        "groundtruth_recall": recall,
    }

    if mode == "huim":
        huim_cfg = config["huim"]
        util_summary = utility_distribution_summary(transaction_utilities)

        support_map = item_supports(transactions).to_dict()
        utility_map: Dict[int, float] = {}
        for tx, tu in zip(transactions, transaction_utilities):
            per_item = tu / max(1, len(tx))
            for item in tx:
                utility_map[item] = utility_map.get(item, 0.0) + per_item

        decoupling = utility_frequency_decoupling_table(
            item_supports={int(k): float(v) for k, v in support_map.items()},
            item_utilities={int(k): float(v) for k, v in utility_map.items()},
            support_threshold=float(config["validation"].get("support_threshold_for_decoupling", 0.05)),
            utility_threshold=float(huim_cfg["utility_threshold"]),
        )
        decoupling.to_csv(tables_dir / "huim_decoupling_table.csv", index=False)

        generation_diag = _load_generation_diagnostics(config)
        profits = generation_diag.get("huim", {}).get("profits", {})
        if profits:
            profit_alpha = float(profit_power_law_alpha({int(k): int(v) for k, v in profits.items()}))
        else:
            profit_alpha = float("nan")

        _print_step4_huim(
            mode=mode,
            util_summary=util_summary,
            profit_alpha=profit_alpha,
            decoupling_table=decoupling,
            config=config,
            thresholds=thresholds,
        )

        payload["huim"] = {
            "utility_distribution": util_summary,
            "profit_alpha": profit_alpha,
        }
    else:
        _print_step4_huim(
            mode=mode,
            util_summary=None,
            profit_alpha=float("nan"),
            decoupling_table=None,
            config=config,
            thresholds=thresholds,
        )

    summary_path = tables_dir / f"{mode}_validation_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def cli() -> None:
    parser = argparse.ArgumentParser(description="Validation pipeline for synthetic transactional datasets")
    parser.add_argument("--config", type=str, required=True, help="Path to config JSON")
    args = parser.parse_args()
    run_validation(args.config)


if __name__ == "__main__":
    cli()
