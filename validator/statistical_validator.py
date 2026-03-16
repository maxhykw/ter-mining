from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew


def item_supports(transactions: Sequence[Sequence[int]]) -> pd.Series:
    counts: Dict[int, int] = {}
    n = max(1, len(transactions))
    for tx in transactions:
        for item in set(tx):
            counts[item] = counts.get(item, 0) + 1
    support = {item: c / n for item, c in counts.items()}
    return pd.Series(support, name="support").sort_values(ascending=False)


def length_distribution(transactions: Sequence[Sequence[int]]) -> np.ndarray:
    return np.array([len(tx) for tx in transactions], dtype=float)


def fit_power_law_alpha(values: Sequence[float], xmin: float = 1e-6) -> float:
    arr = np.array([v for v in values if v > xmin], dtype=float)
    if len(arr) < 2:
        return float("nan")
    return 1.0 + len(arr) / np.sum(np.log(arr / xmin))


def statistical_summary(transactions: Sequence[Sequence[int]]) -> Dict[str, float]:
    supports = item_supports(transactions)
    lengths = length_distribution(transactions)
    return {
        "support_alpha": float(fit_power_law_alpha(supports.values, xmin=max(1e-6, supports.min() if not supports.empty else 1e-6))),
        "length_skewness": float(skew(lengths)) if len(lengths) > 2 else float("nan"),
        "avg_length": float(lengths.mean()) if len(lengths) else 0.0,
        "std_length": float(lengths.std()) if len(lengths) else 0.0,
    }


def reproducibility_across_runs(run_summaries: Sequence[Dict[str, float]]) -> pd.DataFrame:
    if not run_summaries:
        return pd.DataFrame()
    df = pd.DataFrame(run_summaries)
    return df.agg(["mean", "std", "min", "max"]).transpose().reset_index(names="metric")


def plot_support_loglog(transactions: Sequence[Sequence[int]], output_file: str | Path) -> None:
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    supports = item_supports(transactions)
    if supports.empty:
        return

    x = np.arange(1, len(supports) + 1)
    y = supports.values
    plt.figure(figsize=(6, 4))
    plt.loglog(x, y, marker="o", linestyle="none", alpha=0.8)
    plt.xlabel("Item rank")
    plt.ylabel("Support")
    plt.title("Log-Log Item Support Distribution")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def plot_transaction_length_hist(transactions: Sequence[Sequence[int]], output_file: str | Path) -> None:
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    lengths = length_distribution(transactions)
    if len(lengths) == 0:
        return

    plt.figure(figsize=(6, 4))
    plt.hist(lengths, bins=min(30, max(5, int(lengths.max()))), alpha=0.85)
    plt.xlabel("Transaction length")
    plt.ylabel("Count")
    plt.title("Transaction Length Distribution")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()
