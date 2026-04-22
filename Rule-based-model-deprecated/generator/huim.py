from __future__ import annotations

import numpy as np

from .distributions import sample_power_law_values, sample_quantity


def _itemset_utility(transactions: list[dict], itemset: tuple[int, ...]) -> int:
    target = set(itemset)
    total = 0
    for tx in transactions:
        if target.issubset(set(tx["items"])):
            total += sum(int(tx["utilities"][item]) for item in itemset)
    return int(total)


def _itemset_support(transactions: list[dict], itemset: tuple[int, ...]) -> int:
    target = set(itemset)
    return sum(1 for tx in transactions if target.issubset(set(tx["items"])))


def _match_pattern(patterns: list, itemset: list[int] | tuple[int, ...]):
    normalized = tuple(sorted(int(x) for x in itemset))
    for pattern in patterns:
        if pattern.itemset == normalized:
            return pattern
    raise ValueError(
        f"HUIM target itemset {normalized} does not match any planted FIM pattern. "
        "In this implementation, HUIM targets must be a subset of the planted rule-based patterns."
    )


def assign_huim_roles(patterns: list, cfg: dict) -> None:
    huim_cfg = cfg["huim"]
    freq_threshold = float(cfg.get("freq_support_threshold", 0.10))

    explicit_huis = huim_cfg.get("ground_truth_huis", [])
    explicit_low = huim_cfg.get("low_utility_frequent_patterns", [])

    if explicit_huis:
        for entry in explicit_huis:
            pattern = _match_pattern(patterns, entry["itemset"])
            if "target_utility" in entry:
                pattern.target_utility = int(entry["target_utility"])
            if "role" in entry:
                pattern.role = str(entry["role"])
            else:
                pattern.role = "rare_high_utility" if pattern.target_support < freq_threshold else "frequent_high_utility"

    for entry in explicit_low:
        pattern = _match_pattern(patterns, entry["itemset"])
        pattern.role = "frequent_low_utility"
        if "target_utility" in entry:
            pattern.target_utility = int(entry["target_utility"])

    if explicit_huis or explicit_low:
        return

    ordered = sorted(patterns, key=lambda p: p.target_support)
    decoupled_count = max(1, int(round(float(huim_cfg.get("decouple_ratio", 0.30)) * max(1, len(patterns)))))
    for pattern in ordered[:decoupled_count]:
        pattern.role = "rare_high_utility"
        if pattern.target_utility is None:
            pattern.target_utility = int(huim_cfg["min_utility_threshold"] * 1.25)

    frequent_candidates = [p for p in sorted(patterns, key=lambda p: p.target_support, reverse=True) if p.target_support >= freq_threshold]
    if frequent_candidates:
        low_pattern = frequent_candidates[0]
        low_pattern.role = "frequent_low_utility"
        low_pattern.target_utility = int(huim_cfg["min_utility_threshold"] * 0.75)
    if len(frequent_candidates) > 1:
        high_pattern = frequent_candidates[1]
        if high_pattern.role == "normal":
            high_pattern.role = "frequent_high_utility"
            high_pattern.target_utility = int(huim_cfg["min_utility_threshold"] * 1.10)


def _base_profit_values(cfg: dict, rng) -> list[int]:
    huim_cfg = cfg["huim"]
    num_items = int(cfg["num_items"])
    low, high = [int(x) for x in huim_cfg["profit_range"]]
    distribution = str(huim_cfg.get("profit_distribution", "power_law")).lower()
    if distribution == "power_law":
        return sample_power_law_values(num_items, low, high, float(huim_cfg.get("profit_alpha", 1.7)), rng)
    if distribution == "uniform":
        return [int(x) for x in rng.integers(low, high + 1, size=num_items).tolist()]
    if distribution == "concentrated":
        values = [low] * num_items
        hotspot_count = max(1, int(round(num_items * 0.10)))
        hot_values = np.linspace(high, max(low + 1, int(high * 0.7)), hotspot_count).astype(int).tolist()
        indices = list(range(num_items))
        rng.shuffle(indices)
        for idx, value in zip(indices[:hotspot_count], hot_values):
            values[idx] = int(value)
        return values
    raise ValueError(f"Unsupported profit distribution: {distribution}")


def generate_profit_table(patterns: list, cfg: dict, rng) -> dict[int, int]:
    num_items = int(cfg["num_items"])
    huim_cfg = cfg["huim"]
    low, high = [int(x) for x in huim_cfg["profit_range"]]
    base_values = _base_profit_values(cfg, rng)
    profits = {item: int(base_values[item - 1]) for item in range(1, num_items + 1)}

    for pattern in patterns:
        if pattern.role == "rare_high_utility":
            forced = max(int(high * 0.90), high - 3)
            for item in pattern.itemset:
                profits[item] = max(profits[item], forced)
        elif pattern.role == "frequent_high_utility":
            forced = max(int(high * 0.65), low + 1)
            for item in pattern.itemset:
                profits[item] = max(profits[item], forced)
        elif pattern.role == "frequent_low_utility":
            forced = max(low, min(low + 2, high))
            for item in pattern.itemset:
                profits[item] = min(profits[item], forced)

    return profits


def _bias_for_item(tx: dict, item: int, pattern_by_name: dict[str, object]) -> str:
    bias = "normal"
    for pattern_name in tx["assigned_patterns"]:
        pattern = pattern_by_name[pattern_name]
        if item not in pattern.itemset_set:
            continue
        if pattern.role == "rare_high_utility":
            return "high"
        if pattern.role == "frequent_high_utility":
            bias = "high"
        elif pattern.role == "frequent_low_utility" and bias == "normal":
            bias = "low"
    return bias


def assign_quantities_and_utilities(transactions: list[dict], patterns: list, profits: dict[int, int], cfg: dict, rng) -> None:
    huim_cfg = cfg["huim"]
    q_low, q_high = [int(x) for x in huim_cfg["quantity_range"]]
    distribution = str(huim_cfg.get("quantity_distribution", "uniform")).lower()
    pattern_by_name = {pattern.name: pattern for pattern in patterns}

    for tx in transactions:
        tx["quantities"] = {}
        tx["utilities"] = {}
        for item in tx["items"]:
            bias = _bias_for_item(tx, item, pattern_by_name)
            quantity = sample_quantity(distribution, q_low, q_high, rng, bias=bias)
            tx["quantities"][item] = int(quantity)
            tx["utilities"][item] = int(quantity * profits[item])


def _boost_pattern_utility(pattern, transactions: list[dict], profits: dict[int, int], target: int, qmax: int) -> None:
    current = _itemset_utility(transactions, pattern.itemset)
    if current >= target:
        return
    relevant = [tx for tx in transactions if set(pattern.itemset).issubset(set(tx["items"]))]
    if not relevant:
        return

    made_progress = True
    while current < target and made_progress:
        made_progress = False
        for tx in relevant:
            for item in pattern.itemset:
                available = qmax - int(tx["quantities"][item])
                if available <= 0:
                    continue
                needed = max(1, int(np.ceil((target - current) / max(1, profits[item]))))
                delta_q = min(available, needed)
                tx["quantities"][item] += delta_q
                tx["utilities"][item] = tx["quantities"][item] * profits[item]
                current += delta_q * profits[item]
                made_progress = True
                if current >= target:
                    return


def _reduce_pattern_utility(pattern, transactions: list[dict], profits: dict[int, int], target_upper: int) -> None:
    current = _itemset_utility(transactions, pattern.itemset)
    if current <= target_upper:
        return
    relevant = [tx for tx in transactions if set(pattern.itemset).issubset(set(tx["items"]))]
    if not relevant:
        return

    made_progress = True
    while current > target_upper and made_progress:
        made_progress = False
        for tx in relevant:
            for item in pattern.itemset:
                reducible = int(tx["quantities"][item]) - 1
                if reducible <= 0:
                    continue
                delta_q = min(reducible, max(1, int(np.ceil((current - target_upper) / max(1, profits[item])))))
                tx["quantities"][item] -= delta_q
                tx["utilities"][item] = tx["quantities"][item] * profits[item]
                current -= delta_q * profits[item]
                made_progress = True
                if current <= target_upper:
                    return


def calibrate_huim_targets(transactions: list[dict], patterns: list, profits: dict[int, int], cfg: dict) -> None:
    huim_cfg = cfg["huim"]
    delta = int(huim_cfg["min_utility_threshold"])
    qmax = int(huim_cfg["max_quantity"])

    for pattern in patterns:
        if pattern.role in {"rare_high_utility", "frequent_high_utility"}:
            target = int(pattern.target_utility or int(delta * 1.10))
            _boost_pattern_utility(pattern, transactions, profits, target, qmax)

    for pattern in patterns:
        if pattern.role == "frequent_low_utility":
            target_upper = int(pattern.target_utility or int(delta * 0.80))
            target_upper = min(target_upper, delta - 1)
            _reduce_pattern_utility(pattern, transactions, profits, target_upper)


def huim_ground_truth_summary(transactions: list[dict], patterns: list, cfg: dict) -> dict:
    delta = int(cfg["huim"]["min_utility_threshold"])
    theta = float(cfg.get("freq_support_threshold", 0.10))
    total_tx = len(transactions)

    entries = []
    contingency = {
        "HUI_and_Frequent": 0,
        "HUI_and_NotFrequent": 0,
        "NotHUI_and_Frequent": 0,
        "NotHUI_and_NotFrequent": 0,
    }

    for pattern in patterns:
        support_count = _itemset_support(transactions, pattern.itemset)
        support_ratio = support_count / total_tx if total_tx else 0.0
        utility = _itemset_utility(transactions, pattern.itemset)
        is_hui = utility >= delta
        is_frequent = support_ratio >= theta
        if is_hui and is_frequent:
            contingency["HUI_and_Frequent"] += 1
        elif is_hui and not is_frequent:
            contingency["HUI_and_NotFrequent"] += 1
        elif (not is_hui) and is_frequent:
            contingency["NotHUI_and_Frequent"] += 1
        else:
            contingency["NotHUI_and_NotFrequent"] += 1

        entries.append(
            {
                "name": pattern.name,
                "itemset": list(pattern.itemset),
                "role": pattern.role,
                "support_count": support_count,
                "measured_support": support_ratio,
                "utility": utility,
                "is_hui": is_hui,
                "is_frequent": is_frequent,
                "target_utility": pattern.target_utility,
            }
        )

    return {
        "min_utility_threshold": delta,
        "frequency_threshold": theta,
        "patterns": entries,
        "decoupling_table": contingency,
    }


def build_huim_annotations(transactions: list[dict], patterns: list, cfg: dict, rng):
    assign_huim_roles(patterns, cfg)
    profits = generate_profit_table(patterns, cfg, rng)
    assign_quantities_and_utilities(transactions, patterns, profits, cfg, rng)
    calibrate_huim_targets(transactions, patterns, profits, cfg)
    summary = huim_ground_truth_summary(transactions, patterns, cfg)
    return profits, summary
