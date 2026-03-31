#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_ofat.py — Generate OFAT (One-Factor-At-a-Time) dataset series for Step 4 validation

This script generates multiple datasets, varying one parameter at a time while keeping others constant.

Usage:
  # FIM density series (5 datasets with different densities)
    python generate_ofat.py --base-config config_fim_minimal.json --param density --values 0.01 0.05 0.10 0.20 0.40

  # FIM dataset size series
    python generate_ofat.py --base-config config_fim_minimal.json --param num_transactions --values 100 500 2000 10000 50000

  # FIM vocabulary size series
    python generate_ofat.py --base-config config_fim_minimal.json --param num_items --values 20 100 500 1000 5000

  # FIM avg length series
    python generate_ofat.py --base-config config_fim_minimal.json --param avg_length --values 3 5 8 15 25

  # FIM noise ratio series
    python generate_ofat.py --base-config config_fim_minimal.json --param noise_ratio --values 0 0.1 0.2 0.4 0.6

  # HUIM max quantity series
    python generate_ofat.py --base-config config_huim_minimal.json --param huim.max_quantity --values 2 5 10 20 50

Notes:
- Requires DEEPSEEK_API_KEY environment variable
- Each case is saved in a subdirectory: outdir/case_<value>/
- Supports nested parameters with dot notation (e.g., "huim.max_quantity")
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List


BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "configs"
RUNS_DIR = BASE_DIR / "runs"
PROMPT_MODES = ("minimal", "narrative", "fewshot", "iterative")


def resolve_input_path(raw: str, fallback_dir: Path) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    cand = fallback_dir / raw
    if cand.exists():
        return cand
    return p


def set_nested_param(config: Dict[str, Any], param_path: str, value: Any) -> None:
    """
    Set a potentially nested parameter in config.
    Example: "huim.max_quantity" sets config["huim"]["max_quantity"] = value
    """
    keys = param_path.split(".")
    current = config
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def get_nested_param(config: Dict[str, Any], param_path: str) -> Any:
    """Get a potentially nested parameter from config."""
    keys = param_path.split(".")
    current = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def adjust_density_constraints(config: Dict[str, Any]) -> None:
    """
    When density changes, adjust avg_length to maintain approximation:
    density ≈ avg_length / num_items
    So avg_length ≈ density * num_items
    """
    density = float(config.get("density", 0.04))
    num_items = int(config.get("num_items", 200))
    avg_length = int(round(density * num_items))
    if avg_length < 1:
        avg_length = 1
    config["avg_length"] = avg_length


def adjust_avg_length_constraints(config: Dict[str, Any]) -> None:
    """
    When avg_length changes, update density:
    density = avg_length / num_items
    """
    avg_length = float(config.get("avg_length", 8))
    num_items = int(config.get("num_items", 200))
    density = avg_length / num_items if num_items > 0 else 0.04
    config["density"] = density


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate OFAT dataset series for Step 4 validation")
    ap.add_argument("--base-config", required=True, help="Base config JSON file (auto-searches ./configs)")
    ap.add_argument("--param", required=True, help="Parameter name to vary (use dot notation for nested, e.g., huim.max_quantity)")
    ap.add_argument("--values", nargs="+", required=True, help="Parameter values to test")
    ap.add_argument("--outdir", default="", help="Output directory for OFAT series (default: ./runs/ofat/<config>_<param>)")
    ap.add_argument("--max-tokens", type=int, default=6500, help="Max tokens per LLM call (default: 6500)")
    ap.add_argument("--dataset-name", default="dataset.dat", help="Dataset filename (default: dataset.dat)")
    ap.add_argument(
        "--prompt-mode",
        default="minimal",
        choices=PROMPT_MODES,
        help="Prompt strategy to use when invoking generate.py",
    )
    args = ap.parse_args()

    # Load base config
    base_config_path = resolve_input_path(args.base_config, CONFIG_DIR)
    if not base_config_path.exists():
        print(f"[ERROR] Base config not found: {base_config_path}", file=sys.stderr)
        return

    with base_config_path.open("r", encoding="utf-8") as f:
        base_config = json.load(f)

    # Determine mode
    mode = "huim" if "huim" in base_config else "fim"

    # Parse values (try as numbers)
    parsed_values = []
    for v in args.values:
        try:
            # Try int first
            parsed_values.append(int(v))
        except ValueError:
            try:
                # Try float
                parsed_values.append(float(v))
            except ValueError:
                # Keep as string
                parsed_values.append(v)

    if args.outdir:
        outdir = Path(args.outdir)
        if not outdir.is_absolute() and str(outdir.parent) in ("", "."):
            outdir = RUNS_DIR / "ofat" / outdir
    else:
        safe_param = args.param.replace(".", "_")
        outdir = RUNS_DIR / "ofat" / f"{base_config_path.stem}_{safe_param}"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Generating OFAT series: {args.param}")
    print(f"[INFO] Base config: {base_config_path}")
    print(f"[INFO] Values: {parsed_values}")
    print(f"[INFO] Mode: {mode}")
    print(f"[INFO] Output directory: {outdir}")
    print()

    # Generate each case
    for idx, value in enumerate(parsed_values, 1):
        case_dir = outdir / f"case_{value}"
        case_dir.mkdir(parents=True, exist_ok=True)

        # Create modified config
        case_config = deepcopy(base_config)
        set_nested_param(case_config, args.param, value)

        # Auto-adjust related parameters if needed
        if args.param == "density":
            adjust_density_constraints(case_config)
        elif args.param == "avg_length":
            adjust_avg_length_constraints(case_config)
        elif args.param == "num_items":
            # If num_items changes, keep density constant but recalc avg_length
            adjust_density_constraints(case_config)

        # Save case config
        case_config_path = case_dir / "config.json"
        with case_config_path.open("w", encoding="utf-8") as f:
            json.dump(case_config, f, indent=2)

        # Generate dataset
        dataset_path = case_dir / args.dataset_name
        cmd = [
            sys.executable,
            str(BASE_DIR / "generate.py"),
            "--config", str(case_config_path),
            "--prompt-mode", args.prompt_mode,
            "--out", str(dataset_path),
            "--max-tokens", str(args.max_tokens),
        ]

        print(f"[{idx}/{len(parsed_values)}] Generating case {value}...")
        print(f"         Config: {case_config_path}")
        print(f"         Dataset: {dataset_path}")

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"         ✅ Success")
            # Print last few lines of output for progress visibility
            lines = result.stdout.strip().split("\n")
            for line in lines[-3:]:
                print(f"         {line}")
        except subprocess.CalledProcessError as e:
            print(f"         ❌ FAILED")
            print(f"         STDOUT: {e.stdout[-500:]}")
            print(f"         STDERR: {e.stderr[-500:]}")
            continue

        print()

    print(f"[OK] OFAT series generation complete!")
    print(f"     Output directory: {outdir}")
    print(f"     Generated {len(parsed_values)} cases")
    print()
    print(f"Next step: Run Step 4 validation")
    print(f"  cd generator")
    print(f"  python validate.py --ofat-dir {outdir} --ofat-param {args.param} --ofat-data-name {args.dataset_name} --spmf ..\\spmf.jar --steps 4")


if __name__ == "__main__":
    main()
