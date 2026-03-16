from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class RepairReport:
    malformed_lines_removed: int
    duplicates_removed: int
    empty_transactions_removed: int
    non_positive_items_removed: int


def parse_spmf_fim_lines(lines: Iterable[str]) -> List[List[int]]:
    transactions: List[List[int]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if ":" in stripped:
            stripped = stripped.split(":", 1)[0].strip()
        tokens = re.findall(r"\d+", stripped)
        if not tokens:
            continue
        items = [int(tok) for tok in tokens]
        transactions.append(items)
    return transactions


def serialize_spmf_fim(transactions: Sequence[Sequence[int]]) -> str:
    return "\n".join(" ".join(map(str, tx)) for tx in transactions)


def repair_fim_transactions(
    transactions: List[List[int]],
    *,
    num_items: int,
    sort_items: bool = True,
) -> Tuple[List[List[int]], RepairReport]:
    malformed = 0
    duplicates = 0
    empties = 0
    non_positive = 0

    repaired: List[List[int]] = []
    for tx in transactions:
        if not isinstance(tx, list):
            malformed += 1
            continue

        filtered = []
        for item in tx:
            if not isinstance(item, int):
                malformed += 1
                continue
            if item <= 0 or item > num_items:
                non_positive += 1
                continue
            filtered.append(item)

        unique = sorted(set(filtered)) if sort_items else list(dict.fromkeys(filtered))
        duplicates += len(filtered) - len(unique)

        if not unique:
            empties += 1
            continue

        repaired.append(unique)

    return repaired, RepairReport(
        malformed_lines_removed=malformed,
        duplicates_removed=duplicates,
        empty_transactions_removed=empties,
        non_positive_items_removed=non_positive,
    )


def enforce_planted_patterns(
    transactions: List[List[int]],
    patterns: List[List[int]],
    target_support: Dict[str, float],
) -> List[List[int]]:
    n = len(transactions)
    if n == 0:
        return transactions

    transactions = [sorted(set(tx)) for tx in transactions]

    for pattern in patterns:
        pattern_set = set(pattern)
        key = ",".join(map(str, pattern))
        support = float(target_support.get(key, 0.0))
        target_count = int(round(support * n))

        present_indices = [i for i, tx in enumerate(transactions) if pattern_set.issubset(tx)]
        missing = max(0, target_count - len(present_indices))
        if missing == 0:
            continue

        candidates = [i for i, tx in enumerate(transactions) if not pattern_set.issubset(tx)]
        for idx in candidates[:missing]:
            transactions[idx] = sorted(set(transactions[idx]).union(pattern_set))

    return transactions


def trim_or_pad_transactions(
    transactions: List[List[int]],
    target_count: int,
) -> List[List[int]]:
    if len(transactions) >= target_count:
        return transactions[:target_count]

    if not transactions:
        return [[1] for _ in range(target_count)]

    result = list(transactions)
    i = 0
    while len(result) < target_count:
        result.append(result[i % len(transactions)])
        i += 1
    return result


def shape_distribution_lightweight(
    transactions: List[List[int]],
    *,
    num_items: int,
    target_avg_length: float,
    alpha_too_high: bool,
    skewness_too_low: bool,
    seed: int,
    intensity: float = 0.25,
) -> List[List[int]]:
    if not transactions:
        return transactions

    rng = np.random.default_rng(seed)
    shaped = [sorted(set(tx)) for tx in transactions]
    n = len(shaped)

    counts: Dict[int, int] = {}
    for tx in shaped:
        for item in tx:
            counts[item] = counts.get(item, 0) + 1

    if counts:
        sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        head_k = max(3, min(len(sorted_items), int(round(0.05 * num_items))))
        head_items = [item for item, _ in sorted_items[:head_k]]
    else:
        head_items = list(range(1, min(num_items, 10) + 1))

    if alpha_too_high:
        sample_size = max(1, int(round(n * 0.10 * intensity)))
        indices = rng.choice(n, size=sample_size, replace=False)
        for idx in indices:
            tx = set(shaped[int(idx)])
            candidate = int(rng.choice(head_items))
            tx.add(candidate)
            shaped[int(idx)] = sorted(tx)

    if skewness_too_low:
        extreme_size = max(1, int(round(n * 0.03 * intensity)))
        indices = rng.choice(n, size=extreme_size, replace=False)
        target_long_len = int(min(num_items, max(target_avg_length * 2.2, target_avg_length + 6)))
        all_items = np.arange(1, num_items + 1)
        for idx in indices:
            tx = set(shaped[int(idx)])
            if len(tx) >= target_long_len:
                continue
            need = target_long_len - len(tx)
            available = np.array([item for item in all_items if item not in tx], dtype=int)
            if len(available) == 0:
                continue
            chosen_size = min(need, len(available))
            chosen = rng.choice(available, size=chosen_size, replace=False)
            for item in chosen.tolist():
                tx.add(int(item))
            shaped[int(idx)] = sorted(tx)

    current_avg = float(np.mean([len(tx) for tx in shaped]))
    if current_avg > target_avg_length * 1.06:
        reduce_target = max(1, int(round((current_avg - target_avg_length) * n)))
        for _ in range(reduce_target):
            idx = int(rng.integers(0, n))
            tx = shaped[idx]
            if len(tx) <= 2:
                continue
            remove_idx = int(rng.integers(0, len(tx)))
            del tx[remove_idx]
            shaped[idx] = sorted(set(tx))

    return [sorted(set(tx)) for tx in shaped]
