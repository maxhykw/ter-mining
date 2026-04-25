#!/usr/bin/env python3
"""
Lightweight performance benchmark for dataset generation.

This script benchmarks end-to-end generation latency for both FIM and HUIM
configurations and stores machine-readable outputs that can be reused in reports.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List


def run_once(config_path: Path, workdir: Path) -> float:
    """Run one generation and return runtime in milliseconds."""
    start = time.perf_counter()
    cmd = [
        sys.executable,
        "generator/generate.py",
        "--config",
        str(config_path),
        "--mock",
        "--quiet",
    ]
    subprocess.run(cmd, cwd=workdir, check=True)
    end = time.perf_counter()
    return (end - start) * 1000.0


def benchmark_config(config_path: Path, workdir: Path, runs: int) -> Dict:
    runtimes = [run_once(config_path=config_path, workdir=workdir) for _ in range(runs)]
    return {
        "config": str(config_path),
        "runs": runs,
        "avg_runtime_ms": mean(runtimes),
        "std_runtime_ms": stdev(runtimes) if len(runtimes) > 1 else 0.0,
        "min_runtime_ms": min(runtimes),
        "max_runtime_ms": max(runtimes),
        "raw_runtime_ms": runtimes,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark synthetic data generation runtime")
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of repeated runs per configuration",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/results/tables/benchmark_generation.json",
        help="Benchmark output JSON path (relative to Hybrid-model/)",
    )
    args = parser.parse_args()

    workdir = Path(__file__).resolve().parents[1]
    configs = [
        workdir / "configs/config_fim_example.json",
        workdir / "configs/config_huim_example.json",
    ]

    results: List[Dict] = []
    for cfg in configs:
        if not cfg.exists():
            continue
        print(f"Benchmarking {cfg.name} ({args.runs} runs)...")
        results.append(benchmark_config(config_path=cfg, workdir=workdir, runs=args.runs))

    output_path = workdir / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved benchmark results to: {output_path}")


if __name__ == "__main__":
    main()

