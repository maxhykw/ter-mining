from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from generator.config_loader import load_config
from generator.llm_generator import generate_transactions, save_generation_result
from validator.groundtruth_validator import compute_pattern_supports, groundtruth_table
from validator.structural_validator import structural_error_table, structural_metrics


def run_generation(config_path: str | Path) -> Dict[str, Any]:
    config = load_config(config_path)
    result = generate_transactions(config)

    raw_path = Path(config["output"]["raw_dataset_path"])
    save_generation_result(result, raw_path)

    metrics = structural_metrics(result.transactions, num_items=int(config["structural"]["num_items"]))
    err_table = structural_error_table(metrics, config["structural"])

    supports = compute_pattern_supports(result.transactions, config["ground_truth"]["patterns"])
    gt_table = groundtruth_table(config["ground_truth"]["target_support"], supports)

    processed_path = Path(config["output"]["processed_dataset_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_path.write_text(result.output_text + "\n", encoding="utf-8")

    gt_path = Path(config["output"]["groundtruth_path"])
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_payload = {
        "target_support": config["ground_truth"]["target_support"],
        "measured_support": supports,
        "generation_diagnostics": result.diagnostics,
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")

    reports_dir = Path("reports/tables")
    reports_dir.mkdir(parents=True, exist_ok=True)
    err_table.to_csv(reports_dir / f"{config['mode']}_structural_error.csv", index=False)
    gt_table.to_csv(reports_dir / f"{config['mode']}_groundtruth_support.csv", index=False)

    return {
        "config": config,
        "result": result,
        "structural_error_table": err_table,
        "groundtruth_table": gt_table,
    }


def cli() -> None:
    parser = argparse.ArgumentParser(description="Synthetic transactional data generator (LLM-driven)")
    parser.add_argument("--config", type=str, required=True, help="Path to config JSON")
    args = parser.parse_args()
    run_generation(args.config)


if __name__ == "__main__":
    cli()
