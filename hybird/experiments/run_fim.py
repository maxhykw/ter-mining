from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

from experiments.collect_metrics import AlgorithmRunMetric, save_metrics


FIM_ALGORITHMS = ["FP-Growth", "Apriori", "Eclat"]


def run_spmf_algorithm(dataset_path: Path, algorithm: str, minsup: float) -> Dict[str, float]:
    """Placeholder for SPMF invocation.

    Replace with a subprocess call to Java SPMF when integrating full pipeline.
    """
    start = time.perf_counter()
    pseudo_pattern_count = int(max(1, 1000 * (1.0 - minsup)))
    runtime = time.perf_counter() - start
    return {
        "runtime_seconds": runtime,
        "number_of_patterns": pseudo_pattern_count,
    }


def run_fim_benchmark(
    dataset_path: str | Path,
    minsup: float,
    recall_reference: float,
    output_dir: str | Path,
) -> List[AlgorithmRunMetric]:
    ds = Path(dataset_path)
    metrics: List[AlgorithmRunMetric] = []

    for algo in FIM_ALGORITHMS:
        result = run_spmf_algorithm(ds, algo, minsup=minsup)
        metrics.append(
            AlgorithmRunMetric(
                algorithm=algo,
                mode="FIM",
                runtime_seconds=float(result["runtime_seconds"]),
                number_of_patterns=int(result["number_of_patterns"]),
                recall=float(recall_reference),
                min_threshold=float(minsup),
            )
        )

    save_metrics(metrics, output_dir)
    return metrics
