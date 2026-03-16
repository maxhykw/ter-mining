from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


REQUIRED_TOP_LEVEL_KEYS = {
    "project",
    "mode",
    "application_context",
    "seed",
    "output",
    "structural",
    "ground_truth",
    "generation",
    "validation",
}


def load_config(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    config = normalize_config(config)
    validate_config_schema(config, config_path)
    return config


def normalize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize minimal user-facing config schema into internal schema.

    Supported minimal fields (FIM):
    - num_transactions, num_items, avg_length, density
    - groundtruth: [{itemset:[...], target_support:...}, ...]
    - noise_ratio, output_format

    Supported HUIM extension:
    - huim.profit_distribution, huim.profit_range
    - huim.quantity_distribution, huim.quantity_range
    - huim.minutility_threshold, huim.decouple_ratio
    - huim.ground_truth_huis
    """
    if "structural" in config and "ground_truth" in config:
        return config

    mode = str(config.get("mode", "huim" if "huim" in config else "fim")).lower()

    num_transactions = int(config.get("num_transactions", 1000))
    num_items = int(config.get("num_items", 200))
    avg_length = float(config.get("avg_length", config.get("target_length", 8)))
    density = float(config.get("density", avg_length / max(1, num_items)))

    gt_entries = config.get("groundtruth", [])
    patterns = []
    target_support = {}
    for entry in gt_entries:
        itemset = [int(x) for x in entry.get("itemset", [])]
        if not itemset:
            continue
        patterns.append(itemset)
        key = ",".join(map(str, itemset))
        target_support[key] = float(entry.get("target_support", 0.1))

    if not patterns:
        patterns = [[1, 2], [3, 4, 5]]
        target_support = {"1,2": 0.15, "3,4,5": 0.08}

    normalized: Dict[str, Any] = {
        "project": config.get("project", "Synthetic Transactional Data Generation for FIM and HUIM"),
        "mode": mode,
        "application_context": config.get("application_context", "Simulate retail transactions"),
        "seed": int(config.get("seed", 42)),
        "llm": config.get(
            "llm",
            {
                "provider": "mock",
                "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4000, "seed": int(config.get("seed", 42))},
                "sampling_schedule": {"temperature_step": 0.1, "top_p_step": 0.03, "seed_step": 11},
            },
        ),
        "output": config.get(
            "output",
            {
                "raw_dataset_path": f"datasets/raw/{mode}_raw.txt",
                "processed_dataset_path": f"datasets/processed/{mode}_processed.txt",
                "groundtruth_path": f"datasets/groundtruth/{mode}_groundtruth.json",
            },
        ),
        "structural": {
            "num_transactions": num_transactions,
            "num_items": num_items,
            "avg_length": avg_length,
            "density": density,
        },
        "ground_truth": {
            "patterns": patterns,
            "target_support": target_support,
            "overlap": float(config.get("overlap", 0.2)),
            "noise_ratio": float(config.get("noise_ratio", 0.15)),
        },
        "generation": config.get(
            "generation",
            {
                "max_correction_iterations": int(config.get("max_correction_iterations", 4)),
                "enable_distribution_shaping": True,
                "distribution_shaping_intensity": 0.25,
                "show_progress": True,
            },
        ),
        "pilot": config.get("pilot", {"enabled": True, "num_runs": 5}),
        "validation": config.get(
            "validation",
            {
                "support_tolerance": 0.03,
                "groundtruth_recall_min": 1.0,
                "support_alpha_range": [1.5, 3.0],
                "length_skewness_min": 1.0,
                "support_threshold_for_decoupling": 0.05,
                "decoupling_ratio_tolerance": 0.15,
                "profit_alpha_range": [1.5, 3.5],
                "structural_metric_tolerances": {
                    "num_transactions": 0.01,
                    "num_items": 0.05,
                    "avg_length": 0.10,
                    "density": 0.15,
                },
            },
        ),
    }

    if mode == "huim":
        huim_cfg = config.get("huim", {})
        profit_range = huim_cfg.get("profit_range", [1, 100])
        quantity_range = huim_cfg.get("quantity_range", [1, 5])
        normalized["huim"] = {
            "profit_distribution": huim_cfg.get("profit_distribution", "power_law"),
            "profit_alpha": float(huim_cfg.get("profit_alpha", 2.0)),
            "min_profit": int(profit_range[0]),
            "max_profit": int(profit_range[1]),
            "quantity_distribution": huim_cfg.get("quantity_distribution", "uniform"),
            "quantity_param": float(quantity_range[1]),
            "utility_threshold": float(huim_cfg.get("minutility_threshold", 500)),
            "decoupling_ratio": float(huim_cfg.get("decouple_ratio", 0.3)),
            "ground_truth_huis": huim_cfg.get("ground_truth_huis", []),
        }

    return normalized


def validate_config_schema(config: Dict[str, Any], config_path: Path | None = None) -> None:
    missing = REQUIRED_TOP_LEVEL_KEYS - set(config.keys())
    if missing:
        source = f" in {config_path}" if config_path else ""
        raise ValueError(f"Missing required config keys{source}: {sorted(missing)}")

    structural = config["structural"]
    for key in ["num_transactions", "num_items", "avg_length", "density"]:
        if key not in structural:
            raise ValueError(f"Missing structural key: {key}")

    gt = config["ground_truth"]
    for key in ["patterns", "target_support", "overlap", "noise_ratio"]:
        if key not in gt:
            raise ValueError(f"Missing ground_truth key: {key}")

    if config["mode"].lower() == "huim":
        if "huim" not in config:
            raise ValueError("HUIM mode requires a 'huim' section in config.")
        huim = config["huim"]
        for key in [
            "profit_distribution",
            "quantity_distribution",
            "utility_threshold",
            "decoupling_ratio",
        ]:
            if key not in huim:
                raise ValueError(f"Missing huim key: {key}")
