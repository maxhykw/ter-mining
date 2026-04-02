"""
Plotting utilities for validation.

Generates visualizations for statistical validation:
- Log-log plot for power-law verification
- Histogram for transaction length distribution
- Recall vs threshold curves
"""

import os
import numpy as np
from typing import Dict, List, Tuple, Optional

# Try to import matplotlib, but don't fail if not available
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def check_matplotlib():
    """Check if matplotlib is available."""
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install with: pip install matplotlib"
        )


def plot_powerlaw(
    frequencies: np.ndarray,
    fitted_alpha: Optional[float] = None,
    output_path: Optional[str] = None,
    title: str = "Item Support Distribution (Log-Log)"
) -> Optional[str]:
    """
    Create log-log plot for power-law verification.
    
    Args:
        frequencies: Item frequencies/support values
        fitted_alpha: Fitted power-law exponent (for reference line)
        output_path: Path to save the plot
        title: Plot title
    
    Returns:
        Path to saved plot, or None if not saved
    """
    check_matplotlib()
    
    # Sort frequencies in descending order
    sorted_freq = np.sort(frequencies)[::-1]
    ranks = np.arange(1, len(sorted_freq) + 1)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot data points
    ax.loglog(ranks, sorted_freq, 'b.', markersize=4, alpha=0.7, label='Data')
    
    # Add fitted line if alpha provided
    if fitted_alpha is not None:
        # Power-law: f(r) = C * r^(-alpha)
        C = sorted_freq[0]  # Estimate C from first point
        fitted_line = C * ranks ** (-fitted_alpha)
        ax.loglog(ranks, fitted_line, 'r-', linewidth=2, 
                  label=f'Fitted (α={fitted_alpha:.2f})')
    
    ax.set_xlabel('Rank', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.show()
        return None


def plot_length_histogram(
    lengths: np.ndarray,
    skewness: Optional[float] = None,
    output_path: Optional[str] = None,
    title: str = "Transaction Length Distribution"
) -> Optional[str]:
    """
    Create histogram for transaction length distribution.
    
    Args:
        lengths: Transaction lengths
        skewness: Computed skewness value
        output_path: Path to save the plot
        title: Plot title
    
    Returns:
        Path to saved plot, or None if not saved
    """
    check_matplotlib()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Determine bins
    max_len = int(lengths.max())
    min_len = int(lengths.min())
    n_bins = min(50, max_len - min_len + 1)
    
    # Plot histogram
    ax.hist(lengths, bins=n_bins, edgecolor='black', alpha=0.7, density=True)
    
    # Add mean line
    mean_len = lengths.mean()
    ax.axvline(mean_len, color='r', linestyle='--', linewidth=2, 
               label=f'Mean = {mean_len:.2f}')
    
    # Add skewness annotation
    if skewness is not None:
        ax.annotate(
            f'Skewness = {skewness:.2f}',
            xy=(0.95, 0.95), xycoords='axes fraction',
            ha='right', va='top',
            fontsize=12,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )
    
    ax.set_xlabel('Transaction Length', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.show()
        return None


def plot_profit_distribution(
    profits: np.ndarray,
    top_share: Optional[float] = None,
    output_path: Optional[str] = None,
    title: str = "Profit Distribution (External Utility)"
) -> Optional[str]:
    """
    Plot sorted profit distribution for 80/20 verification.
    
    Args:
        profits: Item profits
        top_share: Share of top 10% items
        output_path: Path to save the plot
        title: Plot title
    
    Returns:
        Path to saved plot, or None if not saved
    """
    check_matplotlib()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Sorted profits (descending)
    sorted_profits = np.sort(profits)[::-1]
    ax1.bar(range(len(sorted_profits)), sorted_profits, alpha=0.7)
    ax1.set_xlabel('Item Rank', fontsize=12)
    ax1.set_ylabel('Profit', fontsize=12)
    ax1.set_title('Profit by Rank (Descending)', fontsize=12)
    
    # Mark top 10%
    n_top = int(len(profits) * 0.1)
    ax1.axvline(n_top, color='r', linestyle='--', linewidth=2, 
                label=f'Top 10% ({n_top} items)')
    ax1.legend()
    
    # Right: Cumulative distribution
    cumsum = np.cumsum(sorted_profits) / sorted_profits.sum()
    ax2.plot(range(len(cumsum)), cumsum, 'b-', linewidth=2)
    ax2.axhline(0.6, color='r', linestyle='--', alpha=0.7, label='60% threshold')
    ax2.axvline(n_top, color='g', linestyle='--', alpha=0.7, label='Top 10% items')
    
    if top_share is not None:
        ax2.annotate(
            f'Top 10% share: {top_share*100:.1f}%',
            xy=(n_top, cumsum[n_top-1] if n_top > 0 else 0),
            xytext=(n_top + len(profits)*0.1, 0.3),
            arrowprops=dict(arrowstyle='->', color='black'),
            fontsize=11
        )
    
    ax2.set_xlabel('Number of Items', fontsize=12)
    ax2.set_ylabel('Cumulative Share of Total Profit', fontsize=12)
    ax2.set_title('Cumulative Profit Distribution', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.show()
        return None


def plot_recall_vs_threshold(
    thresholds: List[float],
    recalls: List[float],
    num_patterns: List[int],
    output_path: Optional[str] = None,
    title: str = "Recall vs Support Threshold"
) -> Optional[str]:
    """
    Plot recall and number of patterns vs support threshold.
    
    Args:
        thresholds: Support threshold values
        recalls: Recall values at each threshold
        num_patterns: Number of patterns mined at each threshold
        output_path: Path to save the plot
        title: Plot title
    
    Returns:
        Path to saved plot, or None if not saved
    """
    check_matplotlib()
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot recall on left y-axis
    color1 = 'tab:blue'
    ax1.set_xlabel('Support Threshold (θ)', fontsize=12)
    ax1.set_ylabel('Recall', color=color1, fontsize=12)
    ax1.plot(thresholds, recalls, 'b-o', linewidth=2, markersize=8, label='Recall')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.axhline(0.8, color='b', linestyle='--', alpha=0.5, label='80% threshold')
    ax1.set_ylim(0, 1.05)
    
    # Plot number of patterns on right y-axis
    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel('# Patterns Mined', color=color2, fontsize=12)
    ax2.plot(thresholds, num_patterns, 'r-s', linewidth=2, markersize=8, label='# Patterns')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
    
    ax1.set_title(title, fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.show()
        return None


def plot_decoupling_table(
    cell_a: int,
    cell_b: int,
    cell_c: int,
    cell_d: int,
    output_path: Optional[str] = None,
    title: str = "Frequency-Utility Decoupling Table"
) -> Optional[str]:
    """
    Plot 2x2 decoupling contingency table.
    
    Args:
        cell_a: Frequent & HUI
        cell_b: Not Frequent & HUI (rare but profitable)
        cell_c: Frequent & Not HUI (frequent but cheap)
        cell_d: Not Frequent & Not HUI
        output_path: Path to save the plot
        title: Plot title
    
    Returns:
        Path to saved plot, or None if not saved
    """
    check_matplotlib()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create table data
    table_data = np.array([[cell_a, cell_b], [cell_c, cell_d]])
    
    # Create heatmap
    im = ax.imshow(table_data, cmap='YlOrRd', aspect='auto')
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            color = 'white' if table_data[i, j] > table_data.max() / 2 else 'black'
            ax.text(j, i, str(table_data[i, j]), ha='center', va='center',
                   fontsize=20, fontweight='bold', color=color)
    
    # Labels
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Frequent (≥θ)', 'Not Frequent (<θ)'], fontsize=11)
    ax.set_yticklabels(['HUI (≥δ)', 'Not HUI (<δ)'], fontsize=11)
    
    # Cell labels
    ax.text(0, 0, '\nCell A', ha='center', va='top', fontsize=9, alpha=0.7)
    ax.text(1, 0, '\nCell B\n(rare but profitable)', ha='center', va='top', fontsize=9, alpha=0.7)
    ax.text(0, 1, '\nCell C\n(frequent but cheap)', ha='center', va='top', fontsize=9, alpha=0.7)
    ax.text(1, 1, '\nCell D', ha='center', va='top', fontsize=9, alpha=0.7)
    
    ax.set_title(title, fontsize=14)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Number of Items', fontsize=11)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.show()
        return None


def plot_ofat_curves(
    dimension_name: str,
    dimension_values: List,
    metrics: Dict[str, List[float]],
    output_path: Optional[str] = None,
    title: Optional[str] = None
) -> Optional[str]:
    """
    Plot OFAT (One Factor At a Time) trend curves.
    
    Args:
        dimension_name: Name of the varying dimension
        dimension_values: Values of the dimension
        metrics: Dict of metric_name -> values
        output_path: Path to save the plot
        title: Plot title (auto-generated if None)
    
    Returns:
        Path to saved plot, or None if not saved
    """
    check_matplotlib()
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    
    if n_metrics == 1:
        axes = [axes]
    
    colors = plt.cm.tab10.colors
    
    for i, (metric_name, values) in enumerate(metrics.items()):
        ax = axes[i]
        ax.plot(dimension_values, values, 'o-', color=colors[i % len(colors)],
               linewidth=2, markersize=8)
        ax.set_xlabel(dimension_name, fontsize=12)
        ax.set_ylabel(metric_name, fontsize=12)
        ax.set_title(f'{metric_name} vs {dimension_name}', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Use log scale for certain dimensions
        if dimension_name.lower() in ['size', 'vocabulary', '|d|', '|i|']:
            ax.set_xscale('log')
    
    if title:
        fig.suptitle(title, fontsize=14, y=1.02)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return output_path
    else:
        plt.show()
        return None
