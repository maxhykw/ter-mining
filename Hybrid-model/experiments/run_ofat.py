#!/usr/bin/env python3
"""
OFAT Experiment Runner

Runs One-Factor-At-a-Time experiments as specified in TER_DS.md Section 2.3 Step 4.

For each dimension:
1. Generate 5 datasets varying only that parameter
2. Run algorithms at multiple support thresholds (0.05, 0.10, 0.20)
3. Measure: runtime (ms), #patterns, Recall on planted patterns
4. Average over 3 runs

Usage:
    python experiments/run_ofat.py --mode fim --dimension density
    python experiments/run_ofat.py --mode fim --all
    python experiments/run_ofat.py --mode huim --dimension max_quantity
"""

import json
import os
import sys
import time
import subprocess
import argparse
import tempfile
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.ofat_config import (
    FIM_DIMENSIONS, HUIM_DIMENSIONS,
    generate_ofat_configs, save_ofat_configs
)
from generator.utils.spmf_formatter import SPMFFormatter
from generator.utils.spmf_runner import SPMFRunner


@dataclass
class ExperimentResult:
    """Result from a single experiment run."""
    dimension: str
    value: Any
    algorithm: str
    support_threshold: float
    run_index: int
    
    # Metrics
    runtime_ms: float
    num_patterns: int
    recall: float
    precision: float
    
    # Metadata
    dataset_path: str
    groundtruth_path: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass 
class AggregatedResult:
    """Aggregated results across multiple runs."""
    dimension: str
    value: Any
    algorithm: str
    support_threshold: float
    
    # Averaged metrics
    avg_runtime_ms: float
    std_runtime_ms: float
    avg_num_patterns: float
    std_num_patterns: float
    avg_recall: float
    std_recall: float
    
    num_runs: int


class OFATExperimentRunner:
    """
    Runs OFAT experiments with SPMF algorithms.
    """
    
    def __init__(
        self,
        spmf_jar_path: Optional[str] = None,
        output_dir: str = "experiments/results",
        num_runs: int = 3,
        support_thresholds: List[float] = None
    ):
        """
        Initialize the experiment runner.
        
        Args:
            spmf_jar_path: Path to SPMF jar file
            output_dir: Directory for results
            num_runs: Number of runs per configuration
            support_thresholds: Support thresholds to test
        """
        self.spmf_runner = SPMFRunner(spmf_jar_path) if spmf_jar_path else None
        self.output_dir = Path(output_dir)
        self.num_runs = num_runs
        self.support_thresholds = support_thresholds or [0.05, 0.10, 0.20]
        
        # Create output directories
        (self.output_dir / "figures").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "tables").mkdir(parents=True, exist_ok=True)
        
        self.results: List[ExperimentResult] = []
    
    def run_dimension(
        self,
        dimension: str,
        mode: str = "fim",
        config_dir: str = "configs/ofat",
        dataset_dir: str = "datasets"
    ) -> List[AggregatedResult]:
        """
        Run experiments for a single dimension.
        
        Args:
            dimension: Dimension name
            mode: "fim" or "huim"
            config_dir: Directory containing config files
            dataset_dir: Directory for datasets
            
        Returns:
            List of aggregated results
        """
        print(f"\n{'='*60}")
        print(f"OFAT Experiment: {mode.upper()} - {dimension}")
        print(f"{'='*60}")
        
        # Get dimension info
        if mode == "fim":
            if dimension not in FIM_DIMENSIONS:
                raise ValueError(f"Unknown FIM dimension: {dimension}")
            dim_info = FIM_DIMENSIONS[dimension]
        else:
            if dimension not in HUIM_DIMENSIONS:
                raise ValueError(f"Unknown HUIM dimension: {dimension}")
            dim_info = HUIM_DIMENSIONS[dimension]
        
        # Generate configurations if not exist
        config_path = Path(config_dir) / mode / dimension
        if not config_path.exists():
            print(f"Generating configurations for {dimension}...")
            save_ofat_configs(dimension, mode, config_dir, dataset_dir)
        
        # Generate datasets and run experiments
        all_results = []
        
        for value in dim_info["values"]:
            value_str = str(value).replace(".", "_")
            config_file = config_path / f"{dimension}_{value_str}.json"
            
            if not config_file.exists():
                print(f"  Config not found: {config_file}, generating...")
                save_ofat_configs(dimension, mode, config_dir, dataset_dir)
            
            # Load config
            with open(config_file) as f:
                config = json.load(f)
            
            # Generate dataset
            dataset_path = self._generate_dataset(config, value_str, dimension, mode, dataset_dir)

            if dataset_path is None:
                print(f"  ⚠ Failed to generate dataset for {dimension}={value}")
                continue

            # For HUIM, determine the utility threshold to pass to the miner.
            # For the utility_threshold dimension the OFAT value IS the threshold;
            # for all other HUIM dimensions use the fixed threshold from config.
            if mode == "huim":
                if dimension == "utility_threshold":
                    huim_min_utility = int(value)
                else:
                    huim_min_utility = config.get("huim", {}).get("min_utility_threshold", 3000)
            else:
                huim_min_utility = None

            # FIM sweeps support thresholds; HUIM is parameterized by min_utility,
            # so support_threshold is meaningless — run once per algorithm/value
            # and stamp the result with the absolute utility threshold instead.
            if mode == "huim":
                threshold_values = [float(huim_min_utility)]
            else:
                threshold_values = self.support_thresholds

            for algorithm in dim_info["algorithms"]:
                for threshold in threshold_values:
                    results = self._run_single_experiment(
                        dataset_path=dataset_path,
                        groundtruth_path=dataset_path.replace(".dat", "_groundtruth.json"),
                        algorithm=algorithm,
                        support_threshold=threshold,
                        dimension=dimension,
                        value=value,
                        mode=mode,
                        huim_min_utility=huim_min_utility
                    )
                    all_results.extend(results)
        
        # Aggregate results
        aggregated = self._aggregate_results(all_results)
        
        # Save results
        self._save_results(aggregated, dimension, mode)
        
        return aggregated
    
    def _generate_dataset(
        self,
        config: Dict,
        value_str: str,
        dimension: str,
        mode: str,
        dataset_dir: str
    ) -> Optional[str]:
        """Generate a dataset using the generator."""
        output_path = Path(dataset_dir) / mode / dimension / f"{dimension}_{value_str}"
        dataset_file = f"{output_path}.dat"
        
        # Skip if already exists
        if os.path.exists(dataset_file):
            print(f"  Dataset exists: {dataset_file}")
            return dataset_file
        
        # Create temp config file
        temp_config = Path(dataset_dir) / mode / dimension / f"temp_{dimension}_{value_str}.json"
        temp_config.parent.mkdir(parents=True, exist_ok=True)
        
        # Remove metadata if present
        gen_config = {k: v for k, v in config.items() if not k.startswith("_")}
        
        with open(temp_config, "w") as f:
            json.dump(gen_config, f, indent=2)
        
        # Run generator
        print(f"  Generating dataset: {dimension}={value_str}...")
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "generator/generate.py",
                    "--config", str(temp_config),
                    "--output", str(output_path),
                    "--mock"  # Use mock LLM for speed
                ],
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            if result.returncode != 0:
                print(f"  ⚠ Generation failed: {result.stderr[:200]}")
                return None
            
            print(f"  ✓ Generated: {dataset_file}")
            return dataset_file
            
        except subprocess.TimeoutExpired:
            print(f"  ⚠ Generation timeout")
            return None
        except Exception as e:
            print(f"  ⚠ Generation error: {e}")
            return None
        finally:
            # Cleanup temp config
            if temp_config.exists():
                temp_config.unlink()
    
    def _run_single_experiment(
        self,
        dataset_path: str,
        groundtruth_path: str,
        algorithm: str,
        support_threshold: float,
        dimension: str,
        value: Any,
        mode: str,
        huim_min_utility: Optional[int] = None
    ) -> List[ExperimentResult]:
        """Run a single experiment configuration multiple times."""
        results = []

        for run_idx in range(self.num_runs):
            print(f"    Running {algorithm} @ {support_threshold:.0%} (run {run_idx + 1}/{self.num_runs})...")

            if self.spmf_runner is None:
                result = self._mock_experiment_result(
                    dimension, value, algorithm, support_threshold,
                    run_idx, dataset_path, groundtruth_path
                )
            else:
                result = self._run_spmf_experiment(
                    dataset_path, groundtruth_path, algorithm,
                    support_threshold, dimension, value, run_idx, mode,
                    huim_min_utility=huim_min_utility
                )

            results.append(result)

        return results
    
    def _run_spmf_experiment(
        self,
        dataset_path: str,
        groundtruth_path: str,
        algorithm: str,
        support_threshold: float,
        dimension: str,
        value: Any,
        run_idx: int,
        mode: str,
        huim_min_utility: Optional[int] = None
    ) -> ExperimentResult:
        """Run experiment using SPMF."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            output_path = tmp.name

        try:
            # Run algorithm
            start_time = time.time()

            if mode == "fim":
                spmf_result = self.spmf_runner.run_fim(
                    dataset_path=dataset_path,
                    min_support=support_threshold,
                    algorithm=algorithm,
                    output_path=output_path,
                )
            else:
                # For HUIM use the pre-computed absolute utility threshold.
                # huim_min_utility is either the config's min_utility_threshold
                # (fixed dimensions) or the OFAT value itself (utility_threshold dim).
                spmf_result = self.spmf_runner.run_huim(
                    dataset_path=dataset_path,
                    min_utility=huim_min_utility if huim_min_utility is not None else 3000,
                    algorithm=algorithm,
                    output_path=output_path,
                )

            wall_runtime_ms = (time.time() - start_time) * 1000
            # Prefer SPMF's reported internal runtime when available; otherwise fall
            # back to wall-clock. Failed runs report wall-clock so trends still show.
            runtime_ms = spmf_result.get("runtime_ms") or wall_runtime_ms
            success = bool(spmf_result.get("success"))

            # Count patterns from the parsed SPMF result (works for both FIM and HUIM)
            if mode == "huim":
                num_patterns = spmf_result.get("num_huis", 0) if success else 0
            else:
                num_patterns = spmf_result.get("num_patterns", 0) if success else 0

            # Calculate recall against planted ground-truth
            recall, precision = self._calculate_recall_precision(
                output_path, groundtruth_path, mode
            )
            
            return ExperimentResult(
                dimension=dimension,
                value=value,
                algorithm=algorithm,
                support_threshold=support_threshold,
                run_index=run_idx,
                runtime_ms=runtime_ms,
                num_patterns=num_patterns,
                recall=recall,
                precision=precision,
                dataset_path=dataset_path,
                groundtruth_path=groundtruth_path
            )
        finally:
            if os.path.exists(output_path):
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
    
    def _mock_experiment_result(
        self,
        dimension: str,
        value: Any,
        algorithm: str,
        support_threshold: float,
        run_idx: int,
        dataset_path: str,
        groundtruth_path: str
    ) -> ExperimentResult:
        """Generate mock results when SPMF is not available."""
        import random
        import numpy as np
        
        # Simulate realistic metrics based on parameters
        base_runtime = 100 + random.gauss(0, 10)
        base_patterns = 50
        
        # Adjust based on dimension
        if dimension == "size":
            # Runtime scales with dataset size
            factor = value / 1000
            runtime = base_runtime * factor
            patterns = int(base_patterns * (1 + np.log10(max(1, factor))))
        elif dimension == "density":
            # More patterns with higher density
            runtime = base_runtime * (1 + value * 2)
            patterns = int(base_patterns * (1 + value * 5))
        elif dimension == "vocabulary":
            # More items = potentially more patterns
            runtime = base_runtime * np.log10(max(10, value))
            patterns = int(base_patterns * np.sqrt(value / 100))
        elif dimension == "avg_length":
            # Longer transactions = more patterns
            runtime = base_runtime * (value / 8)
            patterns = int(base_patterns * (value / 8))
        else:
            runtime = base_runtime
            patterns = base_patterns
        
        # Support threshold affects patterns found
        patterns = int(patterns / (support_threshold * 10))
        patterns = max(0, patterns + random.randint(-5, 5))
        
        # Recall typically high for planted patterns
        recall = min(1.0, 0.75 + random.gauss(0.1, 0.05))
        precision = min(1.0, recall * 0.8 + random.gauss(0, 0.1))
        
        return ExperimentResult(
            dimension=dimension,
            value=value,
            algorithm=algorithm,
            support_threshold=support_threshold,
            run_index=run_idx,
            runtime_ms=max(1, runtime),
            num_patterns=max(0, patterns),
            recall=max(0, min(1, recall)),
            precision=max(0, min(1, precision)),
            dataset_path=dataset_path,
            groundtruth_path=groundtruth_path
        )
    
    def _calculate_recall_precision(
        self,
        output_path: str,
        groundtruth_path: str,
        mode: str
    ) -> Tuple[float, float]:
        """Calculate recall and precision for planted patterns.

        FIM ground-truth is saved as ``{"patterns": [...]}`` and SPMF output
        lines look like ``"1 2 3 #SUP: 100"``. HUIM ground-truth is saved as
        ``{"huis": [...]}`` and SPMF output lines look like
        ``"1 2 3 #UTIL: 620"``. Splitting on ``#`` keeps just the items prefix
        for both, but the ground-truth key differs by mode.
        """
        if not os.path.exists(output_path) or not os.path.exists(groundtruth_path):
            return 0.0, 0.0

        with open(groundtruth_path) as f:
            groundtruth = json.load(f)

        # Parse mined patterns (works for both #SUP and #UTIL formats)
        mined_patterns = set()
        with open(output_path) as f:
            for line in f:
                parts = line.strip().split("#")
                if parts:
                    items = tuple(sorted(int(x) for x in parts[0].strip().split() if x.isdigit()))
                    if items:
                        mined_patterns.add(items)

        # HUIM uses "huis", FIM uses "patterns"
        gt_key = "huis" if mode == "huim" else "patterns"
        planted = groundtruth.get(gt_key, [])
        if not planted:
            return 0.0, 0.0

        found = 0
        for p in planted:
            itemset = tuple(sorted(p["itemset"]))
            if itemset in mined_patterns:
                found += 1

        recall = found / len(planted) if planted else 0.0
        precision = found / len(mined_patterns) if mined_patterns else 0.0

        return recall, precision
    
    def _aggregate_results(
        self,
        results: List[ExperimentResult]
    ) -> List[AggregatedResult]:
        """Aggregate results across runs."""
        import numpy as np
        from collections import defaultdict
        
        # Group by (dimension, value, algorithm, threshold)
        groups = defaultdict(list)
        for r in results:
            key = (r.dimension, r.value, r.algorithm, r.support_threshold)
            groups[key].append(r)
        
        aggregated = []
        for (dim, val, alg, thresh), runs in groups.items():
            runtimes = [r.runtime_ms for r in runs]
            patterns = [r.num_patterns for r in runs]
            recalls = [r.recall for r in runs]
            
            aggregated.append(AggregatedResult(
                dimension=dim,
                value=val,
                algorithm=alg,
                support_threshold=thresh,
                avg_runtime_ms=np.mean(runtimes),
                std_runtime_ms=np.std(runtimes),
                avg_num_patterns=np.mean(patterns),
                std_num_patterns=np.std(patterns),
                avg_recall=np.mean(recalls),
                std_recall=np.std(recalls),
                num_runs=len(runs)
            ))
        
        return aggregated
    
    def _save_results(
        self,
        results: List[AggregatedResult],
        dimension: str,
        mode: str
    ):
        """Save results to CSV and JSON."""
        import csv
        
        # CSV output
        csv_path = self.output_dir / "tables" / f"{mode}_{dimension}_results.csv"
        
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "dimension", "value", "algorithm", "support_threshold",
                "avg_runtime_ms", "std_runtime_ms",
                "avg_num_patterns", "std_num_patterns",
                "avg_recall", "std_recall", "num_runs"
            ])
            
            for r in results:
                writer.writerow([
                    r.dimension, r.value, r.algorithm, r.support_threshold,
                    f"{r.avg_runtime_ms:.2f}", f"{r.std_runtime_ms:.2f}",
                    f"{r.avg_num_patterns:.1f}", f"{r.std_num_patterns:.1f}",
                    f"{r.avg_recall:.3f}", f"{r.std_recall:.3f}", r.num_runs
                ])
        
        print(f"  Results saved: {csv_path}")
        
        # JSON output
        json_path = self.output_dir / "tables" / f"{mode}_{dimension}_results.json"
        with open(json_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
    
    def run_all_dimensions(self, mode: str = "fim") -> Dict[str, List[AggregatedResult]]:
        """Run experiments for all dimensions in a mode."""
        dimensions = FIM_DIMENSIONS if mode == "fim" else HUIM_DIMENSIONS
        
        all_results = {}
        for dimension in dimensions.keys():
            all_results[dimension] = self.run_dimension(dimension, mode)
        
        return all_results


def main():
    """CLI entry point — parse arguments and execute OFAT experiments."""
    parser = argparse.ArgumentParser(description="Run OFAT experiments")
    parser.add_argument("--mode", choices=["fim", "huim"], required=True,
                       help="Experiment mode")
    parser.add_argument("--dimension", type=str, default=None,
                       help="Specific dimension (default: all)")
    parser.add_argument("--all", action="store_true",
                       help="Run all dimensions")
    parser.add_argument("--spmf", type=str, default=None,
                       help="Path to SPMF jar file")
    parser.add_argument("--output-dir", type=str, default="experiments/results",
                       help="Output directory for results")
    parser.add_argument("--num-runs", type=int, default=3,
                       help="Number of runs per configuration")
    
    args = parser.parse_args()
    
    runner = OFATExperimentRunner(
        spmf_jar_path=args.spmf,
        output_dir=args.output_dir,
        num_runs=args.num_runs
    )
    
    if args.all or args.dimension is None:
        print(f"\nRunning ALL {args.mode.upper()} dimensions...")
        results = runner.run_all_dimensions(args.mode)
        print(f"\n✓ Completed {len(results)} dimensions")
    else:
        results = runner.run_dimension(args.dimension, args.mode)
        print(f"\n✓ Completed dimension: {args.dimension}")
    
    print(f"\nResults saved to: {args.output_dir}/tables/")


if __name__ == "__main__":
    main()
