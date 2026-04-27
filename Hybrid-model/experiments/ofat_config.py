"""
OFAT Experiment Configuration Generator

Generates configuration files for One-Factor-At-a-Time experiments
as specified in TER_DS.md Section 2.3 Step 4.

FIM Dimensions:
- density: 0.01, 0.05, 0.10, 0.20, 0.40
- size: 100, 500, 2000, 10000, 50000
- vocabulary: 20, 100, 500, 1000, 5000
- avg_length: 3, 5, 8, 15, 25
- num_patterns: 5, 10, 30, 60, 100
- noise: 0, 0.1, 0.2, 0.4, 0.6

HUIM Dimensions:
- utility_threshold: 5 values between δmin and δmax
- profit_variance: uniform, power_law, concentrated
- max_quantity: 2, 5, 10, 20, 50
- decouple_ratio: 0, 0.10, 0.25, 0.50
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from pathlib import Path


# ============================================================
# OFAT Dimension Definitions (from TER_DS.md)
# ============================================================

FIM_DIMENSIONS = {
    "density": {
        "values": [0.01, 0.05, 0.10, 0.20, 0.40],
        "param_key": "density",
        "algorithms": ["FPGrowth_itemsets", "Eclat"],
        "description": "Dataset density ρ"
    },
    "size": {
        "values": [100, 500, 2000, 10000, 50000],
        "param_key": "num_transactions",
        "algorithms": ["FPGrowth_itemsets"],
        "description": "Number of transactions |D|"
    },
    "vocabulary": {
        "values": [20, 100, 500, 1000, 5000],
        "param_key": "num_items",
        "algorithms": ["Apriori", "FPGrowth_itemsets"],
        "description": "Vocabulary size |I|"
    },
    "avg_length": {
        "values": [3, 5, 8, 15, 25],
        "param_key": "avg_length",
        "algorithms": ["Eclat", "FPGrowth_itemsets"],
        "description": "Average transaction length l̄"
    },
    "num_patterns": {
        "values": [5, 10, 30, 60, 100],
        "param_key": "groundtruth_count",
        "algorithms": ["FPGrowth_itemsets"],
        "description": "Number of planted patterns P"
    },
    "noise": {
        "values": [0.0, 0.1, 0.2, 0.4, 0.6],
        "param_key": "noise_ratio",
        "algorithms": ["FPGrowth_itemsets"],
        "description": "Noise ratio η"
    }
}

HUIM_DIMENSIONS = {
    "utility_threshold": {
        "values": [500, 1000, 3000, 8000, 20000],
        "param_key": "min_utility_threshold",
        "algorithms": ["HUI-Miner"],
        "description": "Utility threshold δ"
    },
    "max_quantity": {
        "values": [2, 5, 10, 20, 50],
        "param_key": "max_quantity",
        "algorithms": ["HUI-Miner"],
        "description": "Maximum quantity Qmax"
    },
    "decouple_ratio": {
        "values": [0.0, 0.10, 0.25, 0.50],
        "param_key": "decouple_ratio",
        "algorithms": ["HUI-Miner"],
        "description": "Decoupling ratio ru"
    },
    "profit_variance": {
        "values": ["uniform", "power_law", "concentrated"],
        "param_key": "profit_distribution",
        "algorithms": ["HUI-Miner"],
        "description": "Profit distribution type"
    }
}

# Default base configurations
FIM_BASE_CONFIG = {
    "mode": "fim",
    "llm": {
        "provider": "deepseek",
        "domain": "grocery_store",
        "generate_names": False  # Disable LLM for OFAT experiments
    },
    "num_transactions": 1000,
    "num_items": 200,
    "avg_length": 8,
    "density": 0.04,
    "groundtruth": [
        {"itemset": [3, 17, 42], "target_support": 0.25},
        {"itemset": [5, 99], "target_support": 0.10},
        {"itemset": [12, 34, 56], "target_support": 0.15}
    ],
    "pattern_overlap": 0.0,
    "noise_ratio": 0.15,
    "statistical": {
        "powerlaw_alpha": 2.0,
        "length_distribution": "negative_binomial",
        "random_seed": 42
    },
    "output_format": "spmf"
}

HUIM_BASE_CONFIG = {
    "mode": "huim",
    "llm": {
        "provider": "deepseek",
        "domain": "electronics_retail",
        "generate_names": False
    },
    "num_transactions": 1000,
    "num_items": 200,
    "avg_length": 8,
    "density": 0.04,
    "groundtruth": [
        {"itemset": [5, 23], "target_support": 0.12, "target_utility_ratio": 0.08},
        {"itemset": [11, 45, 78], "target_support": 0.08, "target_utility_ratio": 0.15}
    ],
    "pattern_overlap": 0.0,
    "noise_ratio": 0.15,
    "huim": {
        "profit_range": [1, 100],
        "quantity_range": [1, 5],
        "max_quantity": 5,
        "profit_distribution": "power_law",
        "quantity_distribution": "uniform",
        "decouple_ratio": 0.3,
        "min_utility_threshold": 3000,
        "ground_truth_huis": [
            {"itemset": [5, 23], "target_utility": 5000},
            {"itemset": [11, 45, 78], "target_utility": 6000}
        ]
    },
    "statistical": {
        "powerlaw_alpha": 2.0,
        "length_distribution": "negative_binomial",
        "random_seed": 42
    },
    "output_format": "spmf"
}


@dataclass
class OFATExperimentConfig:
    """Configuration for an OFAT experiment series."""
    dimension: str
    mode: str  # "fim" or "huim"
    values: List[Any]
    param_key: str
    algorithms: List[str]
    base_config: Dict[str, Any]
    output_dir: str
    num_runs: int = 3  # Number of runs for averaging
    support_thresholds: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.20])


def generate_ofat_configs(
    dimension: str,
    mode: str = "fim",
    output_dir: str = "datasets",
    num_runs: int = 3
) -> List[Dict[str, Any]]:
    """
    Generate configuration files for OFAT experiment on a given dimension.
    
    Args:
        dimension: Name of the dimension to vary
        mode: "fim" or "huim"
        output_dir: Base output directory
        num_runs: Number of runs per configuration
        
    Returns:
        List of configuration dictionaries
    """
    if mode == "fim":
        if dimension not in FIM_DIMENSIONS:
            raise ValueError(f"Unknown FIM dimension: {dimension}. Available: {list(FIM_DIMENSIONS.keys())}")
        dim_info = FIM_DIMENSIONS[dimension]
        base_config = FIM_BASE_CONFIG.copy()
    else:
        if dimension not in HUIM_DIMENSIONS:
            raise ValueError(f"Unknown HUIM dimension: {dimension}. Available: {list(HUIM_DIMENSIONS.keys())}")
        dim_info = HUIM_DIMENSIONS[dimension]
        base_config = HUIM_BASE_CONFIG.copy()
    
    configs = []
    
    for i, value in enumerate(dim_info["values"]):
        config = _deep_copy_dict(base_config)
        
        # Set the varying parameter
        param_key = dim_info["param_key"]
        
        if param_key == "groundtruth_count":
            # Special handling for number of patterns
            config["groundtruth"] = _generate_patterns(value, config["num_items"])
        elif param_key == "max_quantity":
            # max_quantity must update quantity_range[1]; the generator reads
            # quantity_range, not a standalone max_quantity field
            min_qty = config["huim"]["quantity_range"][0]
            config["huim"]["quantity_range"] = [min_qty, value]
        elif param_key in config:
            config[param_key] = value
        elif "huim" in config and param_key in config["huim"]:
            config["huim"][param_key] = value
        elif "statistical" in config and param_key in config["statistical"]:
            config["statistical"][param_key] = value
        
        # Recalculate density if needed
        if param_key in ["num_items", "avg_length"]:
            config["density"] = config["avg_length"] / config["num_items"]
        
        # Update seed for each value point
        config["statistical"]["random_seed"] = 42 + i
        
        # Set output path
        value_str = str(value).replace(".", "_")
        config["output_path"] = f"{output_dir}/{mode}/{dimension}/{dimension}_{value_str}/"
        
        configs.append({
            "dimension": dimension,
            "value": value,
            "value_index": i,
            "config": config,
            "algorithms": dim_info["algorithms"],
            "num_runs": num_runs
        })
    
    return configs


def _deep_copy_dict(d: Dict) -> Dict:
    """Deep copy a dictionary."""
    import copy
    return copy.deepcopy(d)


def _generate_patterns(num_patterns: int, num_items: int) -> List[Dict]:
    """Generate ground-truth patterns configuration."""
    import random
    random.seed(42)
    
    patterns = []
    used_items = set()
    
    for i in range(num_patterns):
        # Pattern size: 2-4 items
        size = random.randint(2, min(4, num_items // num_patterns))
        
        # Select items not used in other patterns (for minimal overlap)
        available = [j for j in range(1, num_items + 1) if j not in used_items]
        if len(available) < size:
            available = list(range(1, num_items + 1))
        
        itemset = sorted(random.sample(available, size))
        used_items.update(itemset)
        
        # Target support: 0.05 - 0.30
        target_support = round(0.05 + random.random() * 0.25, 2)
        
        patterns.append({
            "itemset": itemset,
            "target_support": target_support
        })
    
    return patterns


def save_ofat_configs(
    dimension: str,
    mode: str = "fim",
    output_dir: str = "configs/ofat",
    dataset_dir: str = "datasets"
) -> List[str]:
    """
    Save OFAT configurations to JSON files.
    
    Args:
        dimension: Dimension to vary
        mode: "fim" or "huim"
        output_dir: Directory for config files
        dataset_dir: Directory for generated datasets
        
    Returns:
        List of saved configuration file paths
    """
    configs = generate_ofat_configs(dimension, mode, dataset_dir)
    
    # Create output directory
    config_dir = Path(output_dir) / mode / dimension
    config_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    for cfg in configs:
        value_str = str(cfg["value"]).replace(".", "_")
        filename = f"{dimension}_{value_str}.json"
        filepath = config_dir / filename
        
        # Add metadata
        output_config = {
            "_metadata": {
                "dimension": dimension,
                "value": cfg["value"],
                "algorithms": cfg["algorithms"],
                "num_runs": cfg["num_runs"]
            },
            **cfg["config"]
        }
        
        with open(filepath, "w") as f:
            json.dump(output_config, f, indent=2)
        
        saved_paths.append(str(filepath))
        print(f"Saved: {filepath}")
    
    return saved_paths


def generate_all_ofat_configs(
    mode: str = "fim",
    output_dir: str = "configs/ofat",
    dataset_dir: str = "datasets"
) -> Dict[str, List[str]]:
    """
    Generate all OFAT configurations for a mode.
    
    Returns:
        Dictionary mapping dimension names to list of config file paths
    """
    dimensions = FIM_DIMENSIONS if mode == "fim" else HUIM_DIMENSIONS
    
    all_configs = {}
    for dimension in dimensions.keys():
        print(f"\n=== Generating {mode.upper()} {dimension} configs ===")
        all_configs[dimension] = save_ofat_configs(dimension, mode, output_dir, dataset_dir)
    
    return all_configs


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate OFAT experiment configurations")
    parser.add_argument("--mode", choices=["fim", "huim", "all"], default="all",
                       help="Mode: fim, huim, or all")
    parser.add_argument("--dimension", type=str, default=None,
                       help="Specific dimension to generate (default: all)")
    parser.add_argument("--output-dir", type=str, default="configs/ofat",
                       help="Output directory for config files")
    parser.add_argument("--dataset-dir", type=str, default="datasets",
                       help="Directory for generated datasets")
    
    args = parser.parse_args()
    
    if args.mode == "all":
        modes = ["fim", "huim"]
    else:
        modes = [args.mode]
    
    for mode in modes:
        if args.dimension:
            save_ofat_configs(args.dimension, mode, args.output_dir, args.dataset_dir)
        else:
            generate_all_ofat_configs(mode, args.output_dir, args.dataset_dir)
    
    print("\n✓ OFAT configuration generation complete!")
