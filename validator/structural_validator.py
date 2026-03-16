from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def structural_metrics(transactions: Sequence[Sequence[int]], num_items: int) -> Dict[str, float]:
    n_transactions = len(transactions)
    lengths = np.array([len(tx) for tx in transactions], dtype=float)
    avg_length = float(lengths.mean()) if n_transactions else 0.0
    unique_items = len(set(item for tx in transactions for item in tx))
    density = float(avg_length / max(1, num_items))

    return {
        "num_transactions": float(n_transactions),
        "num_items": float(unique_items),
        "avg_length": avg_length,
        "density": density,
    }


def structural_relative_error(metrics: Dict[str, float], target: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in ["num_transactions", "num_items", "avg_length", "density"]:
        tgt = float(target[key])
        obs = float(metrics[key])
        out[key] = 0.0 if tgt == 0 else (obs - tgt) / tgt
    return out


def structural_error_table(metrics: Dict[str, float], target: Dict[str, Any]) -> pd.DataFrame:
    rel = structural_relative_error(metrics, target)
    rows = []
    for key in ["num_transactions", "num_items", "avg_length", "density"]:
        rows.append(
            {
                "metric": key,
                "target": float(target[key]),
                "observed": float(metrics[key]),
                "relative_error": float(rel[key]),
            }
        )
    return pd.DataFrame(rows)
