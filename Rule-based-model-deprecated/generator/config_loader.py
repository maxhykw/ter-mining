from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from .patterns import DEFAULT_PATTERN_GENERATION


DEFAULT_CONFIG = {
    "mode": "fim",
    "seed": 42,
    "dataset_name": "dataset_01",
    "noise_ratio": 0.15,
    "density_tolerance": 0.015,
    "freq_support_threshold": None,
    "length_distribution": {
        "name": "negative_binomial",
        "dispersion": 2.0,
        "min_length": 1,
    },
    "item_support_distribution": {
        "name": "zipf",
        "alpha": 1.8,
    },
    "pattern_generation": deepcopy(DEFAULT_PATTERN_GENERATION),
    "noise": {
        "background_alpha": 1.8,
        "signal_extra_item_prob": 0.25,
        "noise_transaction_repair": True,
        "max_repair_attempts": 20,
    },
    "output_format": "spmf",
    "output_dir": "datasets/default",
}


DEFAULT_HUIM = {
    "profit_distribution": "power_law",
    "profit_range": [1, 100],
    "profit_alpha": 1.7,
    "quantity_distribution": "uniform",
    "quantity_range": [1, 5],
    "max_quantity": 5,
    "min_utility_threshold": 500,
    "decouple_ratio": 0.30,
    "ground_truth_huis": [],
    "low_utility_frequent_patterns": [],
}


def deep_update(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    cfg = deep_update(DEFAULT_CONFIG, raw)
    if cfg.get("mode", "fim").lower() == "huim":
        cfg["huim"] = deep_update(DEFAULT_HUIM, raw.get("huim", {}))
    return validate_and_normalize_config(cfg)


def _density_from_avg_length(avg_length: float, num_items: int) -> float:
    return float(avg_length) / float(num_items)


def _validate_common(cfg: dict) -> None:
    required = ["num_transactions", "num_items", "avg_length", "density"]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing required configuration fields: {', '.join(missing)}")

    cfg["mode"] = str(cfg.get("mode", "fim")).lower()
    if cfg["mode"] not in {"fim", "huim"}:
        raise ValueError("mode must be either 'fim' or 'huim'")

    if int(cfg["num_transactions"]) <= 0:
        raise ValueError("num_transactions must be positive")
    if int(cfg["num_items"]) <= 1:
        raise ValueError("num_items must be at least 2")
    if float(cfg["avg_length"]) <= 0:
        raise ValueError("avg_length must be positive")
    if not (0.0 < float(cfg["density"]) <= 1.0):
        raise ValueError("density must be in (0, 1]")
    if not (0.0 <= float(cfg["noise_ratio"]) < 1.0):
        raise ValueError("noise_ratio must be in [0, 1)")

    implied_density = _density_from_avg_length(cfg["avg_length"], cfg["num_items"])
    tolerance = float(cfg.get("density_tolerance", 0.015))
    if abs(float(cfg["density"]) - implied_density) > tolerance:
        raise ValueError(
            "density and avg_length are inconsistent for the chosen vocabulary size. "
            f"Expected density close to avg_length/num_items = {implied_density:.4f}, got {cfg['density']}."
        )

    max_coverable = int(cfg["num_transactions"]) * int(round(float(cfg["avg_length"])))
    if max_coverable < int(cfg["num_items"]):
        raise ValueError(
            "The dataset does not contain enough total item occurrences to make almost all items appear at least once. "
            "Increase num_transactions or avg_length, or reduce num_items."
        )

    pattern_cfg = cfg.get("pattern_generation", {})
    if pattern_cfg:
        overlap = float(pattern_cfg.get("overlap", 0.0))
        if not (0.0 <= overlap <= 1.0):
            raise ValueError("pattern_generation.overlap must be in [0, 1]")

    if cfg.get("ground_truth"):
        max_support = 1.0 - float(cfg["noise_ratio"])
        for entry in cfg["ground_truth"]:
            if float(entry["target_support"]) > max_support:
                raise ValueError(
                    f"Target support {entry['target_support']} exceeds 1 - noise_ratio = {max_support:.3f}."
                )


def _validate_huim(cfg: dict) -> None:
    huim = cfg["huim"]
    low, high = [int(x) for x in huim["profit_range"]]
    if low <= 0 or high < low:
        raise ValueError("huim.profit_range must contain positive integers in ascending order")

    q_low, q_high = [int(x) for x in huim["quantity_range"]]
    if q_low <= 0 or q_high < q_low:
        raise ValueError("huim.quantity_range must contain positive integers in ascending order")
    huim["max_quantity"] = int(huim.get("max_quantity", q_high))
    if huim["max_quantity"] < q_high:
        raise ValueError("huim.max_quantity cannot be smaller than the upper quantity bound")
    if int(huim["min_utility_threshold"]) <= 0:
        raise ValueError("huim.min_utility_threshold must be positive")
    if not (0.0 <= float(huim.get("decouple_ratio", 0.30)) <= 1.0):
        raise ValueError("huim.decouple_ratio must be in [0, 1]")


def validate_and_normalize_config(cfg: dict) -> dict:
    cfg = deepcopy(cfg)
    _validate_common(cfg)

    cfg["num_transactions"] = int(cfg["num_transactions"])
    cfg["num_items"] = int(cfg["num_items"])
    cfg["avg_length"] = float(cfg["avg_length"])
    cfg["density"] = float(cfg["density"])
    cfg["noise_ratio"] = float(cfg["noise_ratio"])
    cfg["seed"] = int(cfg.get("seed", 42))
    cfg["dataset_name"] = str(cfg.get("dataset_name", "dataset_01"))
    cfg["output_dir"] = str(cfg.get("output_dir", "datasets/default"))

    if cfg.get("freq_support_threshold") is None:
        supports = [float(p["target_support"]) for p in cfg.get("ground_truth", []) if "target_support" in p]
        if supports:
            cfg["freq_support_threshold"] = max(0.05, min(supports) - 0.05)
        else:
            cfg["freq_support_threshold"] = 0.10
    cfg["freq_support_threshold"] = float(cfg["freq_support_threshold"])

    if cfg["mode"] == "huim":
        cfg["huim"] = deep_update(DEFAULT_HUIM, cfg.get("huim", {}))
        _validate_huim(cfg)

    return cfg


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
