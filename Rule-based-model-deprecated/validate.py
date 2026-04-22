from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generator.config_loader import load_config
from generator.huim import build_huim_annotations
from generator.io_utils import read_fim_dataset, read_huim_dataset, read_json, read_profit_table, save_json, write_fim_dataset, write_huim_dataset, write_profit_table
from generator.mining_eval import decoupling_table_from_dataset, run_fim_validation, run_huim_validation
from generator.patterns import assign_expansion_pools, patterns_from_config
from generator.stats import (
    item_utility_contributions,
    itemset_support_ratio,
    itemset_utility,
    plot_cooccurrence_heatmap,
    plot_length_histogram,
    plot_profit_curve,
    plot_support_loglog,
    reproducibility_table,
    statistical_validation,
    structural_validation,
)
from generator.transactions import build_fim_transactions


def generate_once(cfg: dict):
    import numpy as np

    rng = np.random.default_rng(cfg["seed"])
    patterns = patterns_from_config(cfg, rng)
    assign_expansion_pools(patterns, cfg["num_items"], rng)
    transactions, metadata = build_fim_transactions(cfg, patterns, rng)
    profits = None
    huim_summary = None
    if cfg["mode"] == "huim":
        profits, huim_summary = build_huim_annotations(transactions, patterns, cfg, rng)
    return transactions, patterns, metadata, profits, huim_summary


def reproducibility_metrics(cfg: dict, transactions: list[dict], profits: dict[int, int] | None = None) -> dict:
    base = structural_validation(transactions, cfg, None)
    metrics = {
        "actual_num_transactions": base["actual_num_transactions"],
        "actual_num_items": base["actual_num_items"],
        "actual_avg_length": base["actual_avg_length"],
        "actual_density": base["actual_density"],
    }
    metrics.update(statistical_validation(transactions, profits))
    return metrics


def config_from_groundtruth(groundtruth: dict) -> dict:
    return {
        "mode": groundtruth["mode"],
        "dataset_name": groundtruth.get("dataset_name", "dataset_01"),
        "num_transactions": int(groundtruth["num_transactions"]),
        "num_items": int(groundtruth["num_items"]),
        "avg_length": float(groundtruth["avg_length"]),
        "density": float(groundtruth["density"]),
        "noise_ratio": float(groundtruth.get("noise_ratio", 0.0)),
        "freq_support_threshold": float(groundtruth.get("freq_support_threshold", 0.10)),
        "ground_truth": deepcopy(groundtruth["patterns"]),
        "huim": groundtruth.get("huim", {}),
    }


def direct_ground_truth_check(transactions: list[dict], groundtruth: dict) -> dict:
    rows = []
    for entry in groundtruth["patterns"]:
        itemset = tuple(sorted(int(x) for x in entry["itemset"]))
        measured_support = itemset_support_ratio(transactions, itemset)
        row = {
            "name": entry.get("name", str(itemset)),
            "itemset": list(itemset),
            "target_support": float(entry["target_support"]),
            "measured_support": measured_support,
            "absolute_support_error": abs(measured_support - float(entry["target_support"])),
        }
        if groundtruth["mode"] == "huim":
            row["utility"] = itemset_utility(transactions, itemset)
            row["role"] = entry.get("role", "normal")
            row["target_utility"] = entry.get("target_utility")
        rows.append(row)
    return {"rows": rows}


def save_sweep_plot(rows: list[dict], path: str | Path, title: str) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    thetas = [float(row["theta"]) for row in rows]
    recalls = [float(row["recall"]) for row in rows]
    counts = [float(row["num_patterns"]) for row in rows]

    fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
    ax1.plot(thetas, recalls, marker="o")
    ax1.set_xlabel("Support threshold theta")
    ax1.set_ylabel("Recall")
    ax1.set_title(title)

    ax2 = ax1.twinx()
    ax2.plot(thetas, counts, marker="s")
    ax2.set_ylabel("Number of mined patterns")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_generated_inputs_if_needed(cfg: dict, transactions: list[dict], profits: dict[int, int] | None, output_dir: Path) -> tuple[Path, Path | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / f"{cfg['dataset_name']}.dat"
    if cfg["mode"] == "huim":
        write_huim_dataset(transactions, dataset_path)
        profits_path = output_dir / f"{cfg['dataset_name']}_profits.txt"
        write_profit_table(profits or {}, profits_path)
    else:
        write_fim_dataset(transactions, dataset_path)
        profits_path = None
    return dataset_path, profits_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate rule-based synthetic transactional data.")
    parser.add_argument("--config", help="Path to a configuration JSON file.")
    parser.add_argument("--dataset", help="Path to an existing dataset file.")
    parser.add_argument("--groundtruth", help="Path to an existing ground-truth JSON file.")
    parser.add_argument("--profits", help="Path to an existing profit table (HUIM only).")
    parser.add_argument("--output-dir", default="results/validation", help="Directory for validation reports and figures.")
    parser.add_argument("--spmf-jar", help="Optional path to spmf.jar for mining-based validation.")
    parser.add_argument("--repeat", type=int, default=1, help="Number of repeated generations for reproducibility analysis.")
    parser.add_argument("--fim-algorithms", nargs="*", default=["FPGrowth_itemsets", "Eclat"], help="SPMF FIM algorithms to run.")
    parser.add_argument("--huim-algorithms", nargs="*", default=["HUI-Miner", "FHM"], help="SPMF HUIM algorithms to run.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    reproducibility_rows = []

    if args.config:
        cfg = load_config(args.config)
        transactions, patterns, _metadata, profits, huim_summary = generate_once(cfg)
        groundtruth = {
            "mode": cfg["mode"],
            "dataset_name": cfg["dataset_name"],
            "num_transactions": cfg["num_transactions"],
            "num_items": cfg["num_items"],
            "avg_length": cfg["avg_length"],
            "density": cfg["density"],
            "noise_ratio": cfg["noise_ratio"],
            "freq_support_threshold": cfg.get("freq_support_threshold"),
            "patterns": [],
        }
        for pattern in patterns:
            groundtruth["patterns"].append(
                {
                    "name": pattern.name,
                    "itemset": list(pattern.itemset),
                    "target_support": pattern.target_support,
                    "role": pattern.role,
                    "target_utility": pattern.target_utility,
                }
            )
        if huim_summary is not None:
            groundtruth["huim"] = {
                **huim_summary,
                "profit_distribution": cfg["huim"].get("profit_distribution"),
                "profit_range": cfg["huim"].get("profit_range"),
                "quantity_distribution": cfg["huim"].get("quantity_distribution"),
                "quantity_range": cfg["huim"].get("quantity_range"),
                "max_quantity": cfg["huim"].get("max_quantity"),
                "decouple_ratio": cfg["huim"].get("decouple_ratio"),
            }

        for rep in range(args.repeat):
            rep_cfg = deepcopy(cfg)
            rep_cfg["seed"] = int(cfg["seed"]) + rep
            rep_transactions, _rep_patterns, _rep_meta, rep_profits, _rep_huim = generate_once(rep_cfg)
            reproducibility_rows.append(reproducibility_metrics(rep_cfg, rep_transactions, rep_profits))

        dataset_path, profits_path = write_generated_inputs_if_needed(cfg, transactions, profits, output_dir / "generated")
    else:
        if not args.dataset or not args.groundtruth:
            raise ValueError("Either --config or both --dataset and --groundtruth must be provided.")
        groundtruth = read_json(args.groundtruth)
        cfg = config_from_groundtruth(groundtruth)
        if cfg["mode"] == "huim":
            transactions = read_huim_dataset(args.dataset)
            if not args.profits:
                raise ValueError("HUIM validation requires --profits when validating an existing dataset.")
            profits = read_profit_table(args.profits)
            profits_path = Path(args.profits)
        else:
            transactions = read_fim_dataset(args.dataset)
            profits = None
            profits_path = None
        dataset_path = Path(args.dataset)
        huim_summary = groundtruth.get("huim")

    structural = structural_validation(transactions, cfg, profits)
    statistical = statistical_validation(transactions, profits)
    direct_check = direct_ground_truth_check(transactions, groundtruth)

    alpha = plot_support_loglog(transactions, figures_dir / "support_loglog.png")
    length_skew = plot_length_histogram(transactions, figures_dir / "length_histogram.png")
    plot_cooccurrence_heatmap(transactions, figures_dir / "cooccurrence_heatmap.png")
    if profits is not None:
        utility_contrib = item_utility_contributions(transactions)
        statistical["top_10pct_profit_share"] = plot_profit_curve(profits, figures_dir / "profit_curve.png", title="Sorted profit values")
        statistical["top_10pct_utility_share"] = plot_profit_curve(utility_contrib, figures_dir / "utility_contribution_curve.png", title="Sorted utility contributions")
    structural["plot_support_alpha"] = alpha
    structural["plot_length_skewness"] = length_skew

    reproducibility_summary = reproducibility_table(reproducibility_rows) if reproducibility_rows else {}

    mining_summary = {}
    if args.spmf_jar:
        if cfg["mode"] == "fim":
            mining_summary["fim"] = {}
            for algorithm in args.fim_algorithms:
                result = run_fim_validation(
                    spmf_jar=args.spmf_jar,
                    dataset_path=dataset_path,
                    output_dir=output_dir / "spmf" / algorithm,
                    ground_truth={
                        "patterns": groundtruth["patterns"],
                        "num_transactions": groundtruth["num_transactions"],
                    },
                    algorithm=algorithm,
                )
                mining_summary["fim"][algorithm] = result
                save_sweep_plot(result["sweep"], figures_dir / f"{algorithm}_theta_sweep.png", f"{algorithm} threshold sweep")
        else:
            mining_summary["huim"] = {}
            huim_gt = groundtruth.get("huim", huim_summary)
            if not huim_gt:
                raise ValueError("HUIM ground truth is missing from the validation input.")
            for algorithm in args.huim_algorithms:
                result = run_huim_validation(
                    spmf_jar=args.spmf_jar,
                    dataset_path=dataset_path,
                    output_dir=output_dir / "spmf" / algorithm,
                    huim_ground_truth=huim_gt,
                    algorithm=algorithm,
                )
                mining_summary["huim"][algorithm] = result

    decoupling = None
    if cfg["mode"] == "huim":
        delta = int(groundtruth.get("huim", huim_summary or {}).get("min_utility_threshold", cfg["huim"]["min_utility_threshold"]))
        theta = float(cfg.get("freq_support_threshold", 0.10))
        decoupling = decoupling_table_from_dataset(transactions, groundtruth["patterns"], theta, delta)

    summary = {
        "dataset": str(dataset_path),
        "groundtruth": groundtruth,
        "structural_validation": structural,
        "statistical_validation": statistical,
        "direct_ground_truth_check": direct_check,
        "reproducibility": reproducibility_summary,
        "mining_validation": mining_summary,
    }
    if profits_path is not None:
        summary["profits"] = str(profits_path)
    if decoupling is not None:
        summary["decoupling_table"] = decoupling

    save_json(summary, output_dir / "validation_summary.json")
    print(f"Validation summary saved to: {output_dir / 'validation_summary.json'}")


if __name__ == "__main__":
    main()
