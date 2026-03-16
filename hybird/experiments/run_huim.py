from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

from experiments.collect_metrics import AlgorithmRunMetric, save_metrics


HUIM_ALGORITHMS = ["HUI-Miner", "FHM"]


def run_spmf_huim_algorithm(dataset_path: Path, algorithm: str, minutil: float) -> Dict[str, float]:
    """Placeholder for SPMF invocation in HUIM mode."""
    start = time.perf_counter()
    pseudo_pattern_count = int(max(1, 400 * (1.0 - minutil)))
    runtime = time.perf_counter() - start
    return {
        "runtime_seconds": runtime,
        "number_of_patterns": pseudo_pattern_count,
    }


def run_huim_benchmark(
    dataset_path: str | Path,
    minutil: float,
    recall_reference: float,
    output_dir: str | Path,
) -> List[AlgorithmRunMetric]:
    ds = Path(dataset_path)
    metrics: List[AlgorithmRunMetric] = []

    for algo in HUIM_ALGORITHMS:
        result = run_spmf_huim_algorithm(ds, algo, minutil=minutil)
        metrics.append(
            AlgorithmRunMetric(
                algorithm=algo,
                mode="HUIM",
                runtime_seconds=float(result["runtime_seconds"]),
                number_of_patterns=int(result["number_of_patterns"]),
                recall=float(recall_reference),
                min_threshold=float(minutil),
            )
        )

    save_metrics(metrics, output_dir)
    return metrics
