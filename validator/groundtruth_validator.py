from __future__ import annotations

from typing import Dict, List, Sequence

import pandas as pd


def compute_pattern_supports(
    transactions: Sequence[Sequence[int]],
    patterns: Sequence[Sequence[int]],
) -> Dict[str, float]:
    n = max(1, len(transactions))
    supports: Dict[str, float] = {}
    for pattern in patterns:
        pset = set(pattern)
        count = sum(1 for tx in transactions if pset.issubset(set(tx)))
        supports[",".join(map(str, pattern))] = count / n
    return supports


def compute_recall(
    target_support: Dict[str, float],
    measured_support: Dict[str, float],
    tolerance: float = 0.05,
) -> float:
    if not target_support:
        return 0.0
    good = 0
    for key, target in target_support.items():
        measured = measured_support.get(key, 0.0)
        if abs(measured - target) <= tolerance:
            good += 1
    return good / len(target_support)


def groundtruth_table(
    target_support: Dict[str, float],
    measured_support: Dict[str, float],
) -> pd.DataFrame:
    rows = []
    for pattern, target in target_support.items():
        measured = measured_support.get(pattern, 0.0)
        rows.append(
            {
                "pattern": pattern,
                "target_support": float(target),
                "measured_support": float(measured),
                "abs_error": abs(float(measured) - float(target)),
            }
        )
    return pd.DataFrame(rows)
