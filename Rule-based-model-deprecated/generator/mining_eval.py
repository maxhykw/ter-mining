from __future__ import annotations

import subprocess
import time
from pathlib import Path

from .stats import itemset_support_ratio, itemset_utility


def run_spmf(algorithm: str, spmf_jar: str | Path, input_path: str | Path, output_path: str | Path, *params: str) -> float:
    command = [
        "java",
        "-jar",
        str(spmf_jar),
        "run",
        algorithm,
        str(input_path),
        str(output_path),
        *[str(param) for param in params],
    ]
    start = time.perf_counter()
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    end = time.perf_counter()
    return (end - start) * 1000.0


def parse_fim_output(path: str | Path) -> dict[tuple[int, ...], int]:
    mined: dict[tuple[int, ...], int] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "#SUP:" not in line:
                continue
            left, right = line.split("#SUP:")
            itemset = tuple(sorted(int(token) for token in left.strip().split()))
            support = int(right.strip())
            mined[itemset] = support
    return mined


def parse_huim_output(path: str | Path) -> dict[tuple[int, ...], int]:
    mined: dict[tuple[int, ...], int] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "#UTIL:" not in line:
                continue
            left, right = line.split("#UTIL:")
            itemset = tuple(sorted(int(token) for token in left.strip().split()))
            utility = int(right.strip())
            mined[itemset] = utility
    return mined


def recall_for_planted_patterns(planted_itemsets: list[tuple[int, ...]], mined: dict[tuple[int, ...], int]) -> float:
    if not planted_itemsets:
        return 0.0
    recovered = sum(1 for itemset in planted_itemsets if itemset in mined)
    return recovered / len(planted_itemsets)


def fim_support_accuracy(pattern_entries: list[dict], mined: dict[tuple[int, ...], int], num_transactions: int) -> list[dict]:
    rows = []
    for entry in pattern_entries:
        itemset = tuple(sorted(int(x) for x in entry["itemset"]))
        measured_support = mined.get(itemset, 0) / max(1, num_transactions)
        target_support = float(entry["target_support"])
        rows.append(
            {
                "name": entry.get("name", str(itemset)),
                "itemset": list(itemset),
                "target_support": target_support,
                "measured_support": measured_support,
                "absolute_error": abs(measured_support - target_support),
                "recovered": itemset in mined,
            }
        )
    return rows


def huim_recall_table(pattern_entries: list[dict], mined: dict[tuple[int, ...], int]) -> list[dict]:
    rows = []
    for entry in pattern_entries:
        itemset = tuple(sorted(int(x) for x in entry["itemset"]))
        rows.append(
            {
                "name": entry.get("name", str(itemset)),
                "itemset": list(itemset),
                "target_utility": entry.get("target_utility"),
                "measured_utility_from_miner": mined.get(itemset),
                "recovered": itemset in mined,
                "role": entry.get("role", "normal"),
            }
        )
    return rows


def sweep_fim_thresholds(
    spmf_jar: str | Path,
    algorithm: str,
    dataset_path: str | Path,
    output_dir: str | Path,
    planted_itemsets: list[tuple[int, ...]],
    thresholds: list[float],
) -> list[dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for theta in thresholds:
        output_path = output_dir / f"{algorithm}_theta_{theta:.2f}.txt"
        runtime_ms = run_spmf(algorithm, spmf_jar, dataset_path, output_path, f"{theta:.2f}")
        mined = parse_fim_output(output_path)
        rows.append(
            {
                "theta": theta,
                "runtime_ms": runtime_ms,
                "num_patterns": len(mined),
                "recall": recall_for_planted_patterns(planted_itemsets, mined),
                "output_file": str(output_path),
            }
        )
    return rows


def run_fim_validation(
    spmf_jar: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    ground_truth: dict,
    algorithm: str = "FPGrowth_itemsets",
) -> dict:
    thresholds = [round(x, 2) for x in [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]]
    planted_itemsets = [tuple(sorted(int(x) for x in entry["itemset"])) for entry in ground_truth["patterns"]]
    sweep_rows = sweep_fim_thresholds(spmf_jar, algorithm, dataset_path, output_dir, planted_itemsets, thresholds)
    base_theta = max(0.01, float(min(entry["target_support"] for entry in ground_truth["patterns"])) - 0.05)
    base_out = Path(output_dir) / f"{algorithm}_base_theta.txt"
    runtime_ms = run_spmf(algorithm, spmf_jar, dataset_path, base_out, f"{base_theta:.2f}")
    mined = parse_fim_output(base_out)
    support_rows = fim_support_accuracy(ground_truth["patterns"], mined, int(ground_truth["num_transactions"]))
    recall = recall_for_planted_patterns(planted_itemsets, mined)
    return {
        "algorithm": algorithm,
        "theta": base_theta,
        "runtime_ms": runtime_ms,
        "num_patterns": len(mined),
        "recall": recall,
        "support_rows": support_rows,
        "sweep": sweep_rows,
    }


def run_huim_validation(
    spmf_jar: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    huim_ground_truth: dict,
    algorithm: str = "HUI-Miner",
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    delta = int(huim_ground_truth["min_utility_threshold"])
    output_path = output_dir / f"{algorithm}_delta_{delta}.txt"
    runtime_ms = run_spmf(algorithm, spmf_jar, dataset_path, output_path, str(delta))
    mined = parse_huim_output(output_path)
    planted_huis = [
        tuple(sorted(int(x) for x in entry["itemset"]))
        for entry in huim_ground_truth["patterns"]
        if entry.get("role") in {"rare_high_utility", "frequent_high_utility"}
    ]
    recall = recall_for_planted_patterns(planted_huis, mined)
    return {
        "algorithm": algorithm,
        "delta": delta,
        "runtime_ms": runtime_ms,
        "num_patterns": len(mined),
        "recall": recall,
        "rows": huim_recall_table(huim_ground_truth["patterns"], mined),
    }


def decoupling_table_from_dataset(transactions: list[dict], pattern_entries: list[dict], theta: float, delta: int) -> dict:
    table = {
        "HUI_and_Frequent": 0,
        "HUI_and_NotFrequent": 0,
        "NotHUI_and_Frequent": 0,
        "NotHUI_and_NotFrequent": 0,
    }
    for entry in pattern_entries:
        itemset = tuple(sorted(int(x) for x in entry["itemset"]))
        support = itemset_support_ratio(transactions, itemset)
        utility = itemset_utility(transactions, itemset)
        if utility >= delta and support >= theta:
            table["HUI_and_Frequent"] += 1
        elif utility >= delta and support < theta:
            table["HUI_and_NotFrequent"] += 1
        elif utility < delta and support >= theta:
            table["NotHUI_and_Frequent"] += 1
        else:
            table["NotHUI_and_NotFrequent"] += 1
    return table
