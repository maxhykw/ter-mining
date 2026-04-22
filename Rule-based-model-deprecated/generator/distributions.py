from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def build_zipf_weights(items: Iterable[int], alpha: float, rng) -> dict[int, float]:
    items = list(items)
    if not items:
        return {}
    ranks = np.arange(1, len(items) + 1, dtype=float)
    weights = 1.0 / np.power(ranks, alpha)
    weights = weights / weights.sum()
    shuffled = list(items)
    rng.shuffle(shuffled)
    return {int(item): float(weight) for item, weight in zip(shuffled, weights)}


def weighted_sample_without_replacement(candidates: list[int], weight_map: dict[int, float], k: int, rng) -> list[int]:
    unique_candidates = [int(x) for x in dict.fromkeys(candidates)]
    if k <= 0 or not unique_candidates:
        return []
    if k >= len(unique_candidates):
        return unique_candidates
    weights = np.array([weight_map.get(item, 1.0) for item in unique_candidates], dtype=float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = np.ones_like(weights)
    probs = weights / weights.sum()
    sampled = rng.choice(unique_candidates, size=k, replace=False, p=probs)
    return [int(x) for x in sampled.tolist()]


def rebalance_sum(values: np.ndarray, target_sum: int, lower_bounds: np.ndarray, upper_bound: int, rng) -> np.ndarray:
    values = values.astype(int, copy=True)
    lower_bounds = lower_bounds.astype(int, copy=False)
    current = int(values.sum())
    max_steps = max(1000, len(values) * 20)
    steps = 0
    while current != target_sum and steps < max_steps:
        if current < target_sum:
            candidates = np.where(values < upper_bound)[0]
            if len(candidates) == 0:
                break
            idx = int(rng.choice(candidates))
            values[idx] += 1
            current += 1
        else:
            candidates = np.where(values > lower_bounds)[0]
            if len(candidates) == 0:
                break
            idx = int(rng.choice(candidates))
            values[idx] -= 1
            current -= 1
        steps += 1
    return values


def sample_negative_binomial_lengths(
    n: int,
    mean_length: float,
    num_items: int,
    rng,
    min_length: int = 1,
    dispersion: float = 2.0,
    mandatory_lengths: list[int] | None = None,
) -> list[int]:
    if mean_length <= 0:
        raise ValueError("mean_length must be positive")
    mandatory = np.array(mandatory_lengths or [min_length] * n, dtype=int)
    mandatory = np.maximum(mandatory, min_length)

    extra_mean = max(mean_length - float(mandatory.mean()), 0.2)
    r = max(float(dispersion), 0.3)
    p = r / (r + extra_mean)
    extra = rng.negative_binomial(r, p, size=n)
    lengths = mandatory + extra
    lengths = np.clip(lengths, mandatory, num_items)

    target_total = int(round(mean_length * n))
    lengths = rebalance_sum(
        values=lengths,
        target_sum=target_total,
        lower_bounds=mandatory,
        upper_bound=num_items,
        rng=rng,
    )
    return [int(x) for x in lengths.tolist()]


def sample_power_law_values(n: int, low: int, high: int, alpha: float, rng) -> list[int]:
    if n <= 0:
        return []
    ranks = np.arange(1, n + 1, dtype=float)
    curve = 1.0 / np.power(ranks, alpha)
    curve = curve / curve.max()
    values = low + (high - low) * curve
    values = np.rint(values).astype(int)
    values = np.clip(values, low, high)
    rng.shuffle(values)
    return [int(x) for x in values.tolist()]


def sample_uniform_inclusive(low: int, high: int, rng) -> int:
    return int(rng.integers(low, high + 1))


def sample_geometric_bounded(low: int, high: int, rng, p: float = 0.45) -> int:
    value = int(rng.geometric(p))
    value = low + value - 1
    return int(min(high, max(low, value)))


def sample_quantity(distribution: str, low: int, high: int, rng, bias: str = "normal") -> int:
    if low > high:
        raise ValueError("quantity lower bound cannot exceed upper bound")
    distribution = distribution.lower()
    if bias == "high":
        split = max(low, math.floor((low + high) / 2))
        low = split
    elif bias == "low":
        high = min(high, max(low, math.floor((low + high) / 2)))

    if distribution == "uniform":
        return sample_uniform_inclusive(low, high, rng)
    if distribution == "geometric":
        return sample_geometric_bounded(low, high, rng)
    raise ValueError(f"Unsupported quantity distribution: {distribution}")
