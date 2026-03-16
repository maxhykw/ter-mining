from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from validator.statistical_validator import fit_power_law_alpha


def parse_huim_lines(lines: Sequence[str]) -> Tuple[List[List[int]], List[int], List[List[int]]]:
    transactions: List[List[int]] = []
    trans_utils: List[int] = []
    item_utils: List[List[int]] = []

    for line in lines:
        if not line.strip():
            continue
        left, middle, right = line.split(":")
        tx = [int(tok) for tok in left.strip().split()]
        tu = int(middle.strip())
        iu = [int(tok) for tok in right.strip().split()]
        transactions.append(tx)
        trans_utils.append(tu)
        item_utils.append(iu)

    return transactions, trans_utils, item_utils


def utility_distribution_summary(transaction_utilities: Sequence[int]) -> Dict[str, float]:
    arr = np.array(transaction_utilities, dtype=float)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def profit_power_law_alpha(profits: Dict[int, int]) -> float:
    values = np.array(list(profits.values()), dtype=float)
    if len(values) < 2:
        return float("nan")
    return float(fit_power_law_alpha(values, xmin=max(1.0, values.min())))


def utility_frequency_decoupling_table(
    item_supports: Dict[int, float],
    item_utilities: Dict[int, float],
    support_threshold: float,
    utility_threshold: float,
) -> pd.DataFrame:
    rows = {("Frequent", "HUI"): 0, ("Frequent", "Not HUI"): 0, ("Not frequent", "HUI"): 0, ("Not frequent", "Not HUI"): 0}

    all_items = set(item_supports) | set(item_utilities)
    for item in all_items:
        freq = item_supports.get(item, 0.0) >= support_threshold
        hui = item_utilities.get(item, 0.0) >= utility_threshold
        key = (
            "Frequent" if freq else "Not frequent",
            "HUI" if hui else "Not HUI",
        )
        rows[key] += 1

    table = pd.DataFrame(
        [
            {"frequency": f, "utility": u, "count": c}
            for (f, u), c in rows.items()
        ]
    )
    return table
