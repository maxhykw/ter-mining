from __future__ import annotations

import argparse

import numpy as np

from generator.config_loader import load_config, save_json as save_config_json
from generator.huim import build_huim_annotations
from generator.io_utils import prepare_output_paths, save_json, write_fim_dataset, write_huim_dataset, write_profit_table
from generator.patterns import assign_expansion_pools, patterns_from_config, serializable_patterns
from generator.stats import itemset_support_count, itemset_support_ratio, itemset_utility, structural_validation
from generator.transactions import build_fim_transactions


def build_ground_truth_payload(cfg: dict, patterns: list, transactions: list[dict], metadata: dict, huim_summary: dict | None = None) -> dict:
    pattern_rows = []
    for pattern in patterns:
        row = {
            "name": pattern.name,
            "itemset": list(pattern.itemset),
            "target_support": pattern.target_support,
            "support_count": itemset_support_count(transactions, pattern.itemset),
            "measured_support": itemset_support_ratio(transactions, pattern.itemset),
            "assigned_transaction_count": len(pattern.assigned_transactions),
            "expansion_pool": pattern.expansion_pool,
            "expansion_strength": pattern.expansion_strength,
            "role": pattern.role,
        }
        if huim_summary is not None:
            row["utility"] = itemset_utility(transactions, pattern.itemset)
            row["target_utility"] = pattern.target_utility
        pattern_rows.append(row)

    payload = {
        "mode": cfg["mode"],
        "dataset_name": cfg["dataset_name"],
        "num_transactions": cfg["num_transactions"],
        "num_items": cfg["num_items"],
        "avg_length": cfg["avg_length"],
        "density": cfg["density"],
        "noise_ratio": cfg["noise_ratio"],
        "freq_support_threshold": cfg.get("freq_support_threshold"),
        "patterns": pattern_rows,
        "generator_family": "rule_based",
        "generator_description": "Seed itemsets + transaction expansion + controlled noise.",
        "metadata": metadata,
    }
    if huim_summary is not None:
        payload["huim"] = {
            **huim_summary,
            "profit_distribution": cfg["huim"].get("profit_distribution"),
            "profit_range": cfg["huim"].get("profit_range"),
            "quantity_distribution": cfg["huim"].get("quantity_distribution"),
            "quantity_range": cfg["huim"].get("quantity_range"),
            "max_quantity": cfg["huim"].get("max_quantity"),
            "decouple_ratio": cfg["huim"].get("decouple_ratio"),
        }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate rule-based synthetic transactional data.")
    parser.add_argument("--config", required=True, help="Path to a JSON configuration file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])

    patterns = patterns_from_config(cfg, rng)
    assign_expansion_pools(patterns, cfg["num_items"], rng)
    transactions, metadata = build_fim_transactions(cfg, patterns, rng)

    huim_summary = None
    profits = None
    if cfg["mode"] == "huim":
        profits, huim_summary = build_huim_annotations(transactions, patterns, cfg, rng)

    paths = prepare_output_paths(cfg)
    if cfg["mode"] == "huim":
        write_huim_dataset(transactions, paths["dataset"])
        write_profit_table(profits or {}, paths["profits"])
    else:
        write_fim_dataset(transactions, paths["dataset"])

    ground_truth = build_ground_truth_payload(cfg, patterns, transactions, metadata, huim_summary)
    save_json(ground_truth, paths["groundtruth"])

    resolved = dict(cfg)
    resolved["resolved_patterns"] = serializable_patterns(patterns)
    resolved["structural_summary"] = structural_validation(transactions, cfg, profits)
    save_config_json(resolved, paths["resolved_config"])

    print(f"Generated dataset: {paths['dataset']}")
    print(f"Ground truth:      {paths['groundtruth']}")
    if cfg["mode"] == "huim":
        print(f"Profit table:      {paths['profits']}")
    print(f"Resolved config:   {paths['resolved_config']}")


if __name__ == "__main__":
    main()
