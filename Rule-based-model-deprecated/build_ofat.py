from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from generator.config_loader import load_config, save_json
from generator.huim import build_huim_annotations
from generator.io_utils import prepare_output_paths, write_fim_dataset, write_huim_dataset, write_profit_table
from generator.patterns import assign_expansion_pools, patterns_from_config, serializable_patterns
from generator.transactions import build_fim_transactions


FIM_PRESETS = {
    "density": [0.01, 0.05, 0.10, 0.20, 0.40],
    "size": [100, 500, 2000, 10000, 50000],
    "vocabulary": [20, 100, 500, 1000, 5000],
    "avg_length": [3, 5, 8, 15, 25],
    "planted_patterns": [5, 10, 30, 60, 100],
    "noise": [0.0, 0.1, 0.2, 0.4, 0.6],
}

HUIM_PRESETS = {
    "utility_threshold": [200, 400, 600, 800, 1000],
    "profit_variance": ["uniform", "power_law", "concentrated"],
    "max_quantity": [2, 5, 10, 20, 50],
    "decouple_ratio": [0.0, 0.10, 0.25, 0.50],
}


def generate_dataset(cfg: dict) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    patterns = patterns_from_config(cfg, rng)
    assign_expansion_pools(patterns, cfg["num_items"], rng)
    transactions, metadata = build_fim_transactions(cfg, patterns, rng)
    profits = None
    huim_summary = None
    if cfg["mode"] == "huim":
        profits, huim_summary = build_huim_annotations(transactions, patterns, cfg, rng)

    paths = prepare_output_paths(cfg)
    if cfg["mode"] == "huim":
        write_huim_dataset(transactions, paths["dataset"])
        write_profit_table(profits or {}, paths["profits"])
    else:
        write_fim_dataset(transactions, paths["dataset"])

    payload = {
        "mode": cfg["mode"],
        "dataset_name": cfg["dataset_name"],
        "num_transactions": cfg["num_transactions"],
        "num_items": cfg["num_items"],
        "avg_length": cfg["avg_length"],
        "density": cfg["density"],
        "noise_ratio": cfg["noise_ratio"],
        "freq_support_threshold": cfg.get("freq_support_threshold"),
        "patterns": serializable_patterns(patterns),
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
    save_json(payload, paths["groundtruth"])
    save_json(cfg, paths["resolved_config"])
    return {
        "dataset": str(paths["dataset"]),
        "groundtruth": str(paths["groundtruth"]),
        "resolved_config": str(paths["resolved_config"]),
        "profits": str(paths["profits"]) if "profits" in paths else None,
    }


def apply_dimension(cfg: dict, dimension: str, value):
    cfg = deepcopy(cfg)
    if dimension == "density":
        cfg["density"] = float(value)
        cfg["avg_length"] = max(1.0, float(value) * cfg["num_items"])
    elif dimension == "size":
        cfg["num_transactions"] = int(value)
    elif dimension == "vocabulary":
        cfg["num_items"] = int(value)
        cfg["density"] = float(cfg["avg_length"]) / float(cfg["num_items"])
        cfg["ground_truth"] = []
        cfg.setdefault("pattern_generation", {})["auto_generate"] = True
    elif dimension == "avg_length":
        cfg["avg_length"] = float(value)
        cfg["density"] = float(cfg["avg_length"]) / float(cfg["num_items"])
    elif dimension == "planted_patterns":
        cfg["ground_truth"] = []
        cfg.setdefault("pattern_generation", {})["auto_generate"] = True
        cfg["pattern_generation"]["num_patterns"] = int(value)
    elif dimension == "noise":
        cfg["noise_ratio"] = float(value)
    elif dimension == "utility_threshold":
        cfg["huim"]["min_utility_threshold"] = int(value)
    elif dimension == "profit_variance":
        cfg["huim"]["profit_distribution"] = str(value)
    elif dimension == "max_quantity":
        cfg["huim"]["max_quantity"] = int(value)
        cfg["huim"]["quantity_range"] = [1, int(value)]
    elif dimension == "decouple_ratio":
        cfg["huim"]["decouple_ratio"] = float(value)
    else:
        raise ValueError(f"Unknown OFAT dimension: {dimension}")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OFAT dataset series for rule-based transactional generation.")
    parser.add_argument("--config", required=True, help="Base configuration JSON.")
    parser.add_argument("--dimension", choices=list(FIM_PRESETS.keys()) + list(HUIM_PRESETS.keys()), help="Single dimension to generate. If omitted, all mode-specific presets are used.")
    parser.add_argument("--output-root", required=True, help="Root directory for the generated OFAT series.")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    presets = FIM_PRESETS if base_cfg["mode"] == "fim" else {**FIM_PRESETS, **HUIM_PRESETS}
    dimensions = [args.dimension] if args.dimension else list(presets.keys())

    manifest = {}
    counter = 1
    for dimension in dimensions:
        values = presets[dimension]
        series_records = []
        for value in values:
            cfg = apply_dimension(base_cfg, dimension, value)
            cfg["dataset_name"] = f"dataset_{counter:02d}"
            cfg["output_dir"] = str(output_root / dimension / cfg["dataset_name"])
            cfg["seed"] = int(base_cfg["seed"]) + counter
            records = generate_dataset(cfg)
            records["dimension"] = dimension
            records["value"] = value
            series_records.append(records)
            counter += 1
        manifest[dimension] = series_records

    save_json(manifest, output_root / "ofat_manifest.json")
    print(f"OFAT manifest saved to: {output_root / 'ofat_manifest.json'}")


if __name__ == "__main__":
    main()
