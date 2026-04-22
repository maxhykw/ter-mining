from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generator.io_utils import read_json


def infer_dimension(summary_path: Path) -> str:
    for part in summary_path.parts:
        if part in {
            "density",
            "size",
            "vocabulary",
            "avg_length",
            "planted_patterns",
            "noise",
            "utility_threshold",
            "profit_variance",
            "max_quantity",
            "decouple_ratio",
        }:
            return part
    return "unknown"


def infer_x_value(summary: dict, dimension: str):
    gt = summary["groundtruth"]
    if dimension == "density":
        return gt["density"]
    if dimension == "size":
        return gt["num_transactions"]
    if dimension == "vocabulary":
        return gt["num_items"]
    if dimension == "avg_length":
        return gt["avg_length"]
    if dimension == "planted_patterns":
        return len(gt["patterns"])
    if dimension == "noise":
        return gt.get("noise_ratio", 0.0)
    if dimension == "utility_threshold":
        return gt.get("huim", {}).get("min_utility_threshold")
    if dimension == "profit_variance":
        return gt.get("huim", {}).get("profit_distribution")
    if dimension == "max_quantity":
        return gt.get("huim", {}).get("max_quantity")
    if dimension == "decouple_ratio":
        return gt.get("huim", {}).get("decouple_ratio")
    return None


def flatten_summary(summary_path: Path) -> list[dict]:
    summary = read_json(summary_path)
    dimension = infer_dimension(summary_path)
    x_value = infer_x_value(summary, dimension)
    rows = []
    mode = summary["groundtruth"]["mode"]

    mining = summary.get("mining_validation", {})
    if mode == "fim" and "fim" in mining:
        for algorithm, result in mining["fim"].items():
            rows.append(
                {
                    "dimension": dimension,
                    "x_value": x_value,
                    "algorithm": algorithm,
                    "mode": mode,
                    "runtime_ms": result.get("runtime_ms"),
                    "num_patterns": result.get("num_patterns"),
                    "recall": result.get("recall"),
                    "dataset": summary.get("dataset"),
                    "summary_path": str(summary_path),
                }
            )
    elif mode == "huim" and "huim" in mining:
        for algorithm, result in mining["huim"].items():
            rows.append(
                {
                    "dimension": dimension,
                    "x_value": x_value,
                    "algorithm": algorithm,
                    "mode": mode,
                    "runtime_ms": result.get("runtime_ms"),
                    "num_patterns": result.get("num_patterns"),
                    "recall": result.get("recall"),
                    "dataset": summary.get("dataset"),
                    "summary_path": str(summary_path),
                }
            )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trend(rows: list[dict], metric: str, path: Path) -> None:
    if not rows:
        return
    grouped = {}
    for row in rows:
        if row["x_value"] is None:
            continue
        key = (row["dimension"], row["algorithm"])
        grouped.setdefault(key, []).append(row)

    for (dimension, algorithm), entries in grouped.items():
        numeric_entries = [entry for entry in entries if entry["x_value"] is not None]
        if len(numeric_entries) < 2:
            continue
        numeric_entries.sort(key=lambda r: float(r["x_value"]))
        plt.figure(figsize=(6, 4))
        plt.plot([float(r["x_value"]) for r in numeric_entries], [float(r[metric]) for r in numeric_entries], marker="o")
        plt.xlabel(dimension)
        plt.ylabel(metric)
        plt.title(f"{algorithm} - {metric} vs {dimension}")
        plt.tight_layout()
        out_path = path / f"{dimension}_{algorithm}_{metric}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=160)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect metrics from validation summaries.")
    parser.add_argument("--root", required=True, help="Root directory to scan recursively for validation_summary.json files.")
    parser.add_argument("--output-csv", required=True, help="Destination CSV file.")
    parser.add_argument("--figure-dir", required=True, help="Directory for aggregated trend curves.")
    args = parser.parse_args()

    root = Path(args.root)
    summaries = sorted(root.rglob("validation_summary.json"))
    rows = []
    for summary_path in summaries:
        rows.extend(flatten_summary(summary_path))

    write_csv(rows, Path(args.output_csv))
    plot_trend(rows, "runtime_ms", Path(args.figure_dir))
    plot_trend(rows, "num_patterns", Path(args.figure_dir))
    plot_trend(rows, "recall", Path(args.figure_dir))
    print(f"Collected {len(rows)} rows into {args.output_csv}")


if __name__ == "__main__":
    main()
