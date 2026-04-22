from __future__ import annotations

import numpy as np

from .distributions import build_zipf_weights, sample_negative_binomial_lengths, weighted_sample_without_replacement


def _support_count(num_transactions: int, support: float) -> int:
    return int(round(num_transactions * support))


def contains_itemset(items: set[int], itemset: tuple[int, ...] | set[int]) -> bool:
    if isinstance(itemset, tuple):
        return set(itemset).issubset(items)
    return itemset.issubset(items)


def _choose_noise_indices(num_transactions: int, noise_ratio: float, rng) -> set[int]:
    noise_count = int(round(num_transactions * noise_ratio))
    if noise_count <= 0:
        return set()
    return {int(x) for x in rng.choice(num_transactions, size=noise_count, replace=False).tolist()}


def allocate_pattern_occurrences(patterns: list, num_transactions: int, noise_ratio: float, rng):
    noise_indices = _choose_noise_indices(num_transactions, noise_ratio, rng)
    signal_indices = [idx for idx in range(num_transactions) if idx not in noise_indices]
    assigned_by_tx: list[list] = [[] for _ in range(num_transactions)]

    for pattern in patterns:
        target_count = _support_count(num_transactions, pattern.target_support)
        if target_count > len(signal_indices):
            raise ValueError(
                f"Pattern {pattern.name} requires {target_count} signal transactions but only "
                f"{len(signal_indices)} non-noise transactions are available."
            )
        chosen = rng.choice(signal_indices, size=target_count, replace=False)
        pattern.assigned_transactions = {int(x) for x in chosen.tolist()}
        for idx in pattern.assigned_transactions:
            assigned_by_tx[idx].append(pattern)
    return assigned_by_tx, noise_indices


def _tx_template(num_transactions: int) -> list[dict]:
    return [
        {
            "items": set(),
            "mandatory_items": set(),
            "assigned_patterns": [],
            "is_noise": False,
            "quantities": {},
            "utilities": {},
        }
        for _ in range(num_transactions)
    ]


def _mandatory_items_from_assignments(transactions: list[dict], assigned_by_tx: list[list]) -> list[int]:
    mandatory_lengths: list[int] = []
    for tx, patterns in zip(transactions, assigned_by_tx):
        tx["assigned_patterns"] = [pattern.name for pattern in patterns]
        if patterns:
            union = set().union(*(set(pattern.itemset) for pattern in patterns))
        else:
            union = set()
        tx["mandatory_items"] = union
        tx["items"] = set(union)
        mandatory_lengths.append(max(1, len(union)))
    return mandatory_lengths


def _fill_pattern_expansions(transactions: list[dict], assigned_by_tx: list[list], target_lengths: list[int], rng) -> None:
    for tx, patterns, target_length in zip(transactions, assigned_by_tx, target_lengths):
        if not patterns:
            continue
        for pattern in patterns:
            if len(tx["items"]) >= target_length:
                break
            pool = list(pattern.expansion_pool)
            rng.shuffle(pool)
            for item in pool:
                if len(tx["items"]) >= target_length:
                    break
                if rng.random() < pattern.expansion_strength:
                    tx["items"].add(int(item))


def _candidate_pool(all_items: list[int], forbidden_items: set[int]) -> list[int]:
    return [item for item in all_items if item not in forbidden_items]


def _fill_background_items(
    transactions: list[dict],
    target_lengths: list[int],
    noise_indices: set[int],
    patterns: list,
    cfg: dict,
    rng,
) -> None:
    all_items = list(range(1, int(cfg["num_items"]) + 1))
    planted_items = set().union(*(set(pattern.itemset) for pattern in patterns)) if patterns else set()
    background_alpha = float(cfg.get("noise", {}).get("background_alpha", cfg.get("item_support_distribution", {}).get("alpha", 1.8)))
    weight_map = build_zipf_weights(all_items, background_alpha, rng)
    noise_only_candidates = [item for item in all_items if item not in planted_items]
    if not noise_only_candidates:
        noise_only_candidates = list(all_items)

    for index, (tx, target_length) in enumerate(zip(transactions, target_lengths)):
        candidates = noise_only_candidates if index in noise_indices else all_items
        current_items = set(tx["items"])
        if len(current_items) >= target_length:
            continue
        available = _candidate_pool(candidates, current_items)
        to_add = target_length - len(current_items)
        sample = weighted_sample_without_replacement(available, weight_map, to_add, rng)
        current_items.update(sample)
        tx["items"] = current_items
        tx["is_noise"] = index in noise_indices


def _removable_pattern_items(tx: dict, pattern) -> list[int]:
    mandatory_items = set(tx["mandatory_items"])
    return [item for item in pattern.itemset if item in tx["items"] and item not in mandatory_items]


def repair_accidental_patterns(transactions: list[dict], patterns: list, cfg: dict, rng) -> None:
    max_attempts = int(cfg.get("noise", {}).get("max_repair_attempts", 20))
    for tx in transactions:
        assigned = set(tx["assigned_patterns"])
        attempts = 0
        changed = True
        while changed and attempts < max_attempts:
            changed = False
            for pattern in patterns:
                if pattern.name in assigned:
                    continue
                if contains_itemset(tx["items"], pattern.itemset):
                    removable = _removable_pattern_items(tx, pattern)
                    if not removable:
                        continue
                    item_to_remove = int(rng.choice(removable))
                    tx["items"].remove(item_to_remove)
                    changed = True
                    break
            attempts += 1


def _measured_supports(transactions: list[dict], patterns: list) -> dict[str, list[int]]:
    support_index: dict[str, list[int]] = {}
    for pattern in patterns:
        support_index[pattern.name] = [
            tx_idx
            for tx_idx, tx in enumerate(transactions)
            if contains_itemset(set(tx["items"]), pattern.itemset)
        ]
    return support_index


def calibrate_supports(transactions: list[dict], patterns: list, rng) -> None:
    support_index = _measured_supports(transactions, patterns)
    for pattern in patterns:
        target_count = len(pattern.assigned_transactions)
        current = support_index[pattern.name]
        extra = [idx for idx in current if idx not in pattern.assigned_transactions]
        for tx_idx in extra[: max(0, len(current) - target_count)]:
            tx = transactions[tx_idx]
            removable = _removable_pattern_items(tx, pattern)
            if not removable:
                continue
            item_to_remove = int(rng.choice(removable))
            tx["items"].remove(item_to_remove)


def rebalance_total_items(transactions: list[dict], target_avg_length: float, num_items: int, patterns: list, rng) -> None:
    target_total = int(round(target_avg_length * len(transactions)))
    current_total = sum(len(tx["items"]) for tx in transactions)
    pattern_itemsets = [set(pattern.itemset) for pattern in patterns]
    weight_map = build_zipf_weights(range(1, num_items + 1), 1.8, rng)
    max_steps = max(1000, len(transactions) * 20)
    steps = 0

    while current_total != target_total and steps < max_steps:
        tx_idx = int(rng.integers(0, len(transactions)))
        tx = transactions[tx_idx]
        if current_total < target_total:
            available = [item for item in range(1, num_items + 1) if item not in tx["items"]]
            if not available:
                steps += 1
                continue
            candidate = weighted_sample_without_replacement(available, weight_map, 1, rng)[0]
            tx["items"].add(candidate)
            if any(itemset.issubset(set(tx["items"])) and not itemset.issubset(set(tx["mandatory_items"])) for itemset in pattern_itemsets):
                tx["items"].remove(candidate)
            else:
                current_total += 1
        else:
            removable = [item for item in tx["items"] if item not in tx["mandatory_items"]]
            if not removable:
                steps += 1
                continue
            item_to_remove = int(rng.choice(removable))
            tx["items"].remove(item_to_remove)
            current_total -= 1
        steps += 1


def ensure_item_coverage(transactions: list[dict], num_items: int, patterns: list, rng) -> None:
    present_items = set().union(*(set(tx["items"]) for tx in transactions)) if transactions else set()
    all_items = set(range(1, num_items + 1))
    missing = sorted(all_items - present_items)
    if not missing:
        return
    pattern_itemsets = [set(pattern.itemset) for pattern in patterns]
    tx_indices = list(range(len(transactions)))

    for item in missing:
        rng.shuffle(tx_indices)
        placed = False
        for tx_idx in tx_indices:
            tx = transactions[tx_idx]
            if item in tx["items"]:
                placed = True
                break
            removable = [x for x in tx["items"] if x not in tx["mandatory_items"]]
            swapped_item = None
            if removable:
                swapped_item = int(rng.choice(removable))
                tx["items"].remove(swapped_item)
            tx["items"].add(item)
            if any(itemset.issubset(set(tx["items"])) and not itemset.issubset(set(tx["mandatory_items"])) for itemset in pattern_itemsets):
                tx["items"].remove(item)
                if swapped_item is not None:
                    tx["items"].add(swapped_item)
                continue
            placed = True
            break
        if not placed:
            raise RuntimeError(f"Could not place missing item {item} without violating planted pattern constraints.")


def finalize_transactions(transactions: list[dict]) -> None:
    for tx in transactions:
        tx["items"] = sorted({int(item) for item in tx["items"]})


def build_fim_transactions(cfg: dict, patterns: list, rng):
    num_transactions = int(cfg["num_transactions"])
    num_items = int(cfg["num_items"])

    transactions = _tx_template(num_transactions)
    assigned_by_tx, noise_indices = allocate_pattern_occurrences(
        patterns=patterns,
        num_transactions=num_transactions,
        noise_ratio=float(cfg["noise_ratio"]),
        rng=rng,
    )

    mandatory_lengths = _mandatory_items_from_assignments(transactions, assigned_by_tx)
    length_cfg = cfg.get("length_distribution", {})
    target_lengths = sample_negative_binomial_lengths(
        n=num_transactions,
        mean_length=float(cfg["avg_length"]),
        num_items=num_items,
        rng=rng,
        min_length=int(length_cfg.get("min_length", 1)),
        dispersion=float(length_cfg.get("dispersion", 2.0)),
        mandatory_lengths=mandatory_lengths,
    )

    _fill_pattern_expansions(transactions, assigned_by_tx, target_lengths, rng)
    _fill_background_items(transactions, target_lengths, noise_indices, patterns, cfg, rng)
    repair_accidental_patterns(transactions, patterns, cfg, rng)
    calibrate_supports(transactions, patterns, rng)
    rebalance_total_items(transactions, cfg["avg_length"], num_items, patterns, rng)
    ensure_item_coverage(transactions, num_items, patterns, rng)
    finalize_transactions(transactions)

    metadata = {
        "noise_indices": sorted(noise_indices),
        "target_lengths": target_lengths,
        "pattern_transaction_counts": {pattern.name: len(pattern.assigned_transactions) for pattern in patterns},
    }
    return transactions, metadata
