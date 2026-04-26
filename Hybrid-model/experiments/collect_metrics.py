#!/usr/bin/env python3
"""
OFAT Metrics Collection and Visualization

Collects experiment results and generates trend curves as specified in TER_DS.md.

For each dimension, generates:
- Runtime vs parameter value curve
- #Patterns vs parameter value curve  
- Recall vs parameter value curve

Output: PDF/PNG figures in experiments/results/figures/
"""

import json
import os
import sys
import argparse
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.ofat_config import FIM_DIMENSIONS, HUIM_DIMENSIONS


@dataclass
class MetricData:
    """Data for a single metric curve."""
    values: List[Any]
    means: List[float]
    stds: List[float]
    label: str


class OFATPlotter:
    """
    Generates OFAT trend curves from experiment results.
    """
    
    def __init__(
        self,
        results_dir: str = "experiments/results",
        output_dir: str = "experiments/results/figures"
    ):
        """Initialise the plotter with input/output directories.

        Args:
            results_dir: Root directory containing JSON experiment result files.
            output_dir: Directory where generated figures will be saved.
                Created automatically if it does not exist.
        """
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot style
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        self.markers = ['o', 's', '^', 'D', 'v']
    
    def load_results(self, mode: str, dimension: str) -> List[Dict]:
        """Load results from CSV file."""
        csv_path = self.results_dir / "tables" / f"{mode}_{dimension}_results.csv"
        
        if not csv_path.exists():
            print(f"  ⚠ Results not found: {csv_path}")
            return []
        
        results = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                results.append({
                    "dimension": row["dimension"],
                    "value": self._parse_value(row["value"]),
                    "algorithm": row["algorithm"],
                    "support_threshold": float(row["support_threshold"]),
                    "avg_runtime_ms": float(row["avg_runtime_ms"]),
                    "std_runtime_ms": float(row["std_runtime_ms"]),
                    "avg_num_patterns": float(row["avg_num_patterns"]),
                    "std_num_patterns": float(row["std_num_patterns"]),
                    "avg_recall": float(row["avg_recall"]),
                    "std_recall": float(row["std_recall"])
                })
        
        return results
    
    def _parse_value(self, value_str: str) -> Any:
        """Parse value string to appropriate type."""
        try:
            if "." in value_str:
                return float(value_str)
            return int(value_str)
        except ValueError:
            return value_str
    
    def plot_dimension(
        self,
        mode: str,
        dimension: str,
        support_threshold: float = 0.10
    ) -> List[str]:
        """
        Generate trend curves for a dimension.
        
        Args:
            mode: "fim" or "huim"
            dimension: Dimension name
            support_threshold: Support threshold to plot
            
        Returns:
            List of generated figure paths
        """
        print(f"\n  Plotting {mode.upper()} {dimension}...")
        
        results = self.load_results(mode, dimension)
        if not results:
            return []
        
        # Filter by support threshold
        filtered = [r for r in results if abs(r["support_threshold"] - support_threshold) < 0.01]
        
        if not filtered:
            # Use first available threshold
            thresholds = set(r["support_threshold"] for r in results)
            support_threshold = min(thresholds)
            filtered = [r for r in results if abs(r["support_threshold"] - support_threshold) < 0.01]
        
        # Get dimension info
        dim_info = FIM_DIMENSIONS.get(dimension) or HUIM_DIMENSIONS.get(dimension)
        if not dim_info:
            return []
        
        # Group by algorithm
        algorithms = sorted(set(r["algorithm"] for r in filtered))
        
        figures = []
        
        # 1. Runtime curve
        fig_path = self._plot_metric_curve(
            filtered, algorithms, dimension,
            metric_key="avg_runtime_ms",
            std_key="std_runtime_ms",
            ylabel="Runtime (ms)",
            title=f"{mode.upper()} - {dim_info['description']} vs Runtime",
            mode=mode,
            log_y=True
        )
        figures.append(fig_path)
        
        # 2. Number of patterns curve
        fig_path = self._plot_metric_curve(
            filtered, algorithms, dimension,
            metric_key="avg_num_patterns",
            std_key="std_num_patterns",
            ylabel="Number of Patterns",
            title=f"{mode.upper()} - {dim_info['description']} vs #Patterns",
            mode=mode,
            log_y=False
        )
        figures.append(fig_path)
        
        # 3. Recall curve
        fig_path = self._plot_metric_curve(
            filtered, algorithms, dimension,
            metric_key="avg_recall",
            std_key="std_recall",
            ylabel="Recall",
            title=f"{mode.upper()} - {dim_info['description']} vs Recall",
            mode=mode,
            log_y=False,
            ylim=(0, 1.1)
        )
        figures.append(fig_path)
        
        return figures
    
    def _plot_metric_curve(
        self,
        results: List[Dict],
        algorithms: List[str],
        dimension: str,
        metric_key: str,
        std_key: str,
        ylabel: str,
        title: str,
        mode: str,
        log_y: bool = False,
        ylim: Optional[Tuple[float, float]] = None
    ) -> str:
        """Plot a single metric curve."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for i, algorithm in enumerate(algorithms):
            alg_results = [r for r in results if r["algorithm"] == algorithm]
            alg_results.sort(key=lambda x: x["value"])
            
            values = [r["value"] for r in alg_results]
            means = [r[metric_key] for r in alg_results]
            stds = [r[std_key] for r in alg_results]
            
            # Convert non-numeric values to indices
            if isinstance(values[0], str):
                x_labels = values
                x_values = list(range(len(values)))
            else:
                x_values = values
                x_labels = None
            
            color = self.colors[i % len(self.colors)]
            marker = self.markers[i % len(self.markers)]
            
            ax.errorbar(
                x_values, means, yerr=stds,
                label=algorithm,
                color=color,
                marker=marker,
                markersize=8,
                linewidth=2,
                capsize=4
            )
        
        ax.set_xlabel(f"{dimension}", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='best')
        
        if log_y and min(means) > 0:
            ax.set_yscale('log')
        
        if ylim:
            ax.set_ylim(ylim)
        
        if x_labels:
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=45)
        
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save figure
        metric_name = metric_key.replace("avg_", "")
        fig_path = self.output_dir / f"{mode}_{dimension}_{metric_name}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved: {fig_path}")
        return str(fig_path)
    
    def plot_comparison(
        self,
        mode: str,
        dimensions: List[str],
        metric_key: str = "avg_runtime_ms",
        support_threshold: float = 0.10
    ) -> str:
        """
        Plot comparison across multiple dimensions.
        
        Creates a multi-panel figure showing how each dimension
        affects the specified metric.
        """
        n_dims = len(dimensions)
        n_cols = min(3, n_dims)
        n_rows = (n_dims + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        axes = np.atleast_2d(axes)
        
        for idx, dimension in enumerate(dimensions):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            results = self.load_results(mode, dimension)
            filtered = [r for r in results if abs(r["support_threshold"] - support_threshold) < 0.01]
            
            if not filtered:
                ax.text(0.5, 0.5, "No data", ha='center', va='center')
                ax.set_title(dimension)
                continue
            
            algorithms = sorted(set(r["algorithm"] for r in filtered))
            
            for i, algorithm in enumerate(algorithms):
                alg_results = sorted(
                    [r for r in filtered if r["algorithm"] == algorithm],
                    key=lambda x: x["value"]
                )
                
                values = [r["value"] for r in alg_results]
                means = [r[metric_key] for r in alg_results]
                
                if isinstance(values[0], str):
                    x_values = list(range(len(values)))
                else:
                    x_values = values
                
                ax.plot(
                    x_values, means,
                    label=algorithm,
                    color=self.colors[i % len(self.colors)],
                    marker=self.markers[i % len(self.markers)],
                    linewidth=2
                )
            
            ax.set_xlabel(dimension)
            ax.set_ylabel(metric_key.replace("avg_", ""))
            ax.set_title(dimension)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # Hide unused axes
        for idx in range(len(dimensions), n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].set_visible(False)
        
        plt.suptitle(f"{mode.upper()} OFAT Comparison: {metric_key}", fontsize=14)
        plt.tight_layout()
        
        fig_path = self.output_dir / f"{mode}_comparison_{metric_key}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Comparison figure: {fig_path}")
        return str(fig_path)
    
    def generate_all_plots(self, mode: str = "fim") -> Dict[str, List[str]]:
        """Generate all plots for a mode."""
        dimensions = FIM_DIMENSIONS if mode == "fim" else HUIM_DIMENSIONS
        
        all_figures = {}
        
        print(f"\n{'='*60}")
        print(f"Generating OFAT Plots: {mode.upper()}")
        print(f"{'='*60}")
        
        for dimension in dimensions.keys():
            figures = self.plot_dimension(mode, dimension)
            all_figures[dimension] = figures
        
        # Generate comparison plots
        dim_list = list(dimensions.keys())
        for metric in ["avg_runtime_ms", "avg_num_patterns", "avg_recall"]:
            self.plot_comparison(mode, dim_list, metric)
        
        return all_figures
    
    def generate_summary_table(self, mode: str = "fim") -> str:
        """Generate a summary table of all results."""
        dimensions = FIM_DIMENSIONS if mode == "fim" else HUIM_DIMENSIONS
        
        summary = []
        
        for dimension in dimensions.keys():
            results = self.load_results(mode, dimension)
            if not results:
                continue
            
            # Aggregate across all configurations
            runtimes = [r["avg_runtime_ms"] for r in results]
            patterns = [r["avg_num_patterns"] for r in results]
            recalls = [r["avg_recall"] for r in results]
            
            summary.append({
                "dimension": dimension,
                "num_configs": len(set((r["value"], r["algorithm"]) for r in results)),
                "min_runtime": min(runtimes),
                "max_runtime": max(runtimes),
                "avg_patterns": np.mean(patterns),
                "avg_recall": np.mean(recalls)
            })
        
        # Save summary
        summary_path = self.results_dir / "tables" / f"{mode}_summary.csv"
        
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "dimension", "num_configs", "min_runtime", "max_runtime",
                "avg_patterns", "avg_recall"
            ])
            writer.writeheader()
            writer.writerows(summary)
        
        print(f"\n  ✓ Summary table: {summary_path}")
        return str(summary_path)


def main():
    """CLI entry point — parse arguments and run the OFAT metric collection pipeline."""
    parser = argparse.ArgumentParser(description="Collect OFAT metrics and generate plots")
    parser.add_argument("--mode", choices=["fim", "huim", "all"], default="all",
                       help="Mode: fim, huim, or all")
    parser.add_argument("--dimension", type=str, default=None,
                       help="Specific dimension to plot (default: all)")
    parser.add_argument("--results-dir", type=str, default="experiments/results",
                       help="Results directory")
    parser.add_argument("--output-dir", type=str, default="experiments/results/figures",
                       help="Output directory for figures")
    
    args = parser.parse_args()
    
    plotter = OFATPlotter(
        results_dir=args.results_dir,
        output_dir=args.output_dir
    )
    
    modes = ["fim", "huim"] if args.mode == "all" else [args.mode]
    
    for mode in modes:
        if args.dimension:
            plotter.plot_dimension(mode, args.dimension)
        else:
            plotter.generate_all_plots(mode)
            plotter.generate_summary_table(mode)
    
    print(f"\n✓ Plotting complete! Figures saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
