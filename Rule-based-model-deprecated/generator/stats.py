from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def transaction_lengths(transactions: list[dict]) -> list[int]:
    return [len(tx["items"]) for tx in transactions]


def total_item_occurrences(transactions: list[dict]) -> int:
    return sum(len(tx["items"]) for tx in transactions)


def distinct_items(transactions: list[dict]) -> set[int]:
    return set().union(*(set(tx["items"]) for tx in transactions)) if transactions else set()


def density(transactions: list[dict], num_items: int) -> float:
    if not transactions or num_items <= 0:
        return 0.0
    return total_item_occurrences(transactions) / (len(transactions) * num_items)


def item_support_counts(transactions: list[dict]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for tx in transactions:
        for item in tx["items"]:
            counts[item] = counts.get(item, 0) + 1
    return counts


def itemset_support_count(transactions: list[dict], itemset: list[int] | tuple[int, ...]) -> int:
    target = set(itemset)
    return sum(1 for tx in transactions if target.issubset(set(tx["items"])))


def itemset_support_ratio(transactions: list[dict], itemset: list[int] | tuple[int, ...]) -> float:
    if not transactions:
        return 0.0
    return itemset_support_count(transactions, itemset) / len(transactions)


def total_utility(transactions: list[dict]) -> int:
    return int(sum(sum(tx.get("utilities", {}).values()) for tx in transactions))


def item_utility_contributions(transactions: list[dict]) -> dict[int, int]:
    contributions: dict[int, int] = {}
    for tx in transactions:
        for item, utility in tx.get("utilities", {}).items():
            contributions[item] = contributions.get(item, 0) + int(utility)
    return contributions


def itemset_utility(transactions: list[dict], itemset: list[int] | tuple[int, ...]) -> int:
    target = set(itemset)
    total = 0
    for tx in transactions:
        if target.issubset(set(tx["items"])):
            total += sum(int(tx["utilities"][item]) for item in target)
    return int(total)


def skewness(values: list[float] | np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 3:
        return 0.0
    mean = values.mean()
    centered = values - mean
    m2 = np.mean(centered ** 2)
    if m2 <= 0:
        return 0.0
    m3 = np.mean(centered ** 3)
    return float(m3 / np.power(m2, 1.5))


def estimate_power_law_alpha_from_rank(counts: list[int] | np.ndarray) -> float:
    values = np.asarray(sorted([int(x) for x in counts if int(x) > 0], reverse=True), dtype=float)
    if values.size < 3:
        return 0.0
    ranks = np.arange(1, values.size + 1, dtype=float)
    log_ranks = np.log(ranks)
    log_values = np.log(values)
    slope, _intercept = np.polyfit(log_ranks, log_values, 1)
    return float(-slope)


def top_fraction_share(values: list[int] | dict[int, int], fraction: float = 0.10) -> float:
    if isinstance(values, dict):
        numeric = sorted((int(v) for v in values.values()), reverse=True)
    else:
        numeric = sorted((int(v) for v in values), reverse=True)
    if not numeric:
        return 0.0
    top_n = max(1, int(math.ceil(len(numeric) * fraction)))
    return sum(numeric[:top_n]) / sum(numeric)


def structural_validation(transactions: list[dict], cfg: dict, profits: dict[int, int] | None = None) -> dict:
    lengths = transaction_lengths(transactions)
    actual_num_transactions = len(transactions)
    actual_num_items = len(distinct_items(transactions))
    actual_avg_length = float(np.mean(lengths)) if lengths else 0.0
    actual_density = density(transactions, int(cfg["num_items"]))

    report = {
        "requested_num_transactions": int(cfg["num_transactions"]),
        "actual_num_transactions": actual_num_transactions,
        "num_transactions_rel_error": abs(actual_num_transactions - int(cfg["num_transactions"])) / max(1, int(cfg["num_transactions"])),
        "requested_num_items": int(cfg["num_items"]),
        "actual_num_items": actual_num_items,
        "num_items_rel_error": abs(actual_num_items - int(cfg["num_items"])) / max(1, int(cfg["num_items"])),
        "requested_avg_length": float(cfg["avg_length"]),
        "actual_avg_length": actual_avg_length,
        "avg_length_rel_error": abs(actual_avg_length - float(cfg["avg_length"])) / max(1e-9, float(cfg["avg_length"])),
        "requested_density": float(cfg["density"]),
        "actual_density": actual_density,
        "density_rel_error": abs(actual_density - float(cfg["density"])) / max(1e-9, float(cfg["density"])),
    }
    if profits is not None:
        report["total_utility"] = total_utility(transactions)
        report["profit_table_integrity_missing"] = len(set(range(1, int(cfg["num_items"]) + 1)) - set(profits.keys()))
    return report


def statistical_validation(transactions: list[dict], profits: dict[int, int] | None = None) -> dict:
    support_counts = item_support_counts(transactions)
    lengths = transaction_lengths(transactions)
    support_alpha = estimate_power_law_alpha_from_rank(list(support_counts.values()))
    length_skewness = skewness(lengths)
    report = {
        "support_power_law_alpha": support_alpha,
        "length_skewness": length_skewness,
    }
    if profits is not None:
        utility_contrib = item_utility_contributions(transactions)
        report["top_10pct_profit_share"] = top_fraction_share(profits, 0.10)
        report["top_10pct_utility_share"] = top_fraction_share(utility_contrib, 0.10)
    return report


def plot_support_loglog(transactions: list[dict], path: str | Path) -> float:
    counts = sorted(item_support_counts(transactions).values(), reverse=True)
    alpha = estimate_power_law_alpha_from_rank(counts)
    if not counts:
        return alpha
    ranks = np.arange(1, len(counts) + 1)
    plt.figure(figsize=(6, 4))
    plt.loglog(ranks, counts, marker="o", linestyle="None", markersize=3)
    plt.xlabel("Item rank")
    plt.ylabel("Support count")
    plt.title(f"Item support rank plot (alpha ~ {alpha:.2f})")
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160)
    plt.close()
    return alpha


def plot_length_histogram(transactions: list[dict], path: str | Path) -> float:
    lengths = transaction_lengths(transactions)
    value = skewness(lengths)
    plt.figure(figsize=(6, 4))
    bins = min(20, max(5, len(set(lengths)))) if lengths else 5
    plt.hist(lengths, bins=bins)
    plt.xlabel("Transaction length")
    plt.ylabel("Frequency")
    plt.title(f"Transaction length distribution (skewness = {value:.2f})")
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160)
    plt.close()
    return value


def plot_profit_curve(profits: dict[int, int] | dict[int, float], path: str | Path, title: str = "Sorted profit values") -> float:
    values = sorted([float(v) for v in profits.values()], reverse=True)
    share = top_fraction_share(values, 0.10)
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(values) + 1), values)
    plt.xlabel("Item rank")
    plt.ylabel("Value")
    plt.title(f"{title} (top 10% share = {share:.2%})")
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160)
    plt.close()
    return share


def plot_cooccurrence_heatmap(transactions: list[dict], path: str | Path, top_k: int = 20) -> None:
    supports = item_support_counts(transactions)
    top_items = [item for item, _count in sorted(supports.items(), key=lambda pair: pair[1], reverse=True)[:top_k]]
    if not top_items:
        return
    matrix = np.zeros((len(top_items), len(top_items)), dtype=float)
    tx_sets = [set(tx["items"]) for tx in transactions]
    for i, left in enumerate(top_items):
        for j, right in enumerate(top_items):
            matrix[i, j] = sum(1 for tx in tx_sets if left in tx and right in tx)
    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation="nearest")
    plt.xticks(range(len(top_items)), [str(x) for x in top_items], rotation=90)
    plt.yticks(range(len(top_items)), [str(x) for x in top_items])
    plt.title("Sample co-occurrence matrix")
    plt.colorbar()
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160)
    plt.close()


def reproducibility_table(metric_rows: list[dict]) -> dict:
    if not metric_rows:
        return {}
    keys = sorted(metric_rows[0].keys())
    summary = {}
    for key in keys:
        values = np.array([float(row[key]) for row in metric_rows], dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        cv = float(std / mean) if abs(mean) > 1e-12 else 0.0
        summary[key] = {
            "mean": mean,
            "std": std,
            "coefficient_of_variation": cv,
        }
    return summary
