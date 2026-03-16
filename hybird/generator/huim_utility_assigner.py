from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class UtilityAssignmentResult:
    profits: Dict[int, int]
    quantities: List[List[int]]
    line_utilities: List[List[int]]
    transaction_utilities: List[int]


def sample_power_law_profits(
    num_items: int,
    alpha: float = 2.0,
    min_profit: int = 1,
    max_profit: int = 100,
    seed: int = 42,
) -> Dict[int, int]:
    rng = np.random.default_rng(seed)
    raw = rng.pareto(alpha, size=num_items) + 1.0
    scaled = min_profit + (raw - raw.min()) / (raw.max() - raw.min() + 1e-9) * (max_profit - min_profit)
    return {item_id: int(round(value)) for item_id, value in enumerate(scaled, start=1)}


def sample_quantities(
    transactions: Sequence[Sequence[int]],
    distribution: str = "poisson",
    param: float = 2.0,
    seed: int = 42,
) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    quantities: List[List[int]] = []
    for tx in transactions:
        if distribution == "poisson":
            qty = np.maximum(1, rng.poisson(lam=param, size=len(tx))).astype(int).tolist()
        elif distribution == "uniform":
            hi = max(2, int(round(param)))
            qty = rng.integers(1, hi + 1, size=len(tx)).astype(int).tolist()
        else:
            qty = [1 for _ in tx]
        quantities.append(qty)
    return quantities


def assign_utilities(
    transactions: Sequence[Sequence[int]],
    profits: Dict[int, int],
    quantities: Sequence[Sequence[int]],
) -> UtilityAssignmentResult:
    line_utilities: List[List[int]] = []
    transaction_utilities: List[int] = []

    for tx, qty in zip(transactions, quantities):
        item_utils = [int(profits[item] * q) for item, q in zip(tx, qty)]
        line_utilities.append(item_utils)
        transaction_utilities.append(int(sum(item_utils)))

    return UtilityAssignmentResult(
        profits=profits,
        quantities=[list(q) for q in quantities],
        line_utilities=line_utilities,
        transaction_utilities=transaction_utilities,
    )


def serialize_spmf_huim(
    transactions: Sequence[Sequence[int]],
    transaction_utilities: Sequence[int],
    item_utilities: Sequence[Sequence[int]],
) -> str:
    lines = []
    for tx, tu, iu in zip(transactions, transaction_utilities, item_utilities):
        left = " ".join(map(str, tx))
        right = " ".join(map(str, iu))
        lines.append(f"{left}:{tu}:{right}")
    return "\n".join(lines)
