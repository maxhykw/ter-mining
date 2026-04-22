from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Pattern:
    name: str
    itemset: tuple[int, ...]
    target_support: float
    expansion_pool_size: int = 5
    expansion_strength: float = 0.55
    role: str = "normal"
    target_utility: int | None = None
    expansion_pool: list[int] = field(default_factory=list)
    assigned_transactions: set[int] = field(default_factory=set)

    @property
    def itemset_set(self) -> set[int]:
        return set(self.itemset)

    @property
    def support_count(self) -> int:
        return len(self.assigned_transactions)


DEFAULT_PATTERN_GENERATION = {
    "auto_generate": False,
    "num_patterns": 5,
    "pattern_sizes": [3, 3, 3, 2, 2],
    "support_range": [0.05, 0.25],
    "overlap": 0.0,
    "expansion_pool_size": 5,
    "expansion_strength": 0.55,
}


def _normalize_itemset(itemset: Iterable[int]) -> tuple[int, ...]:
    values = sorted({int(x) for x in itemset})
    if not values:
        raise ValueError("Pattern itemset cannot be empty.")
    return tuple(values)


def validate_pattern_family(patterns: list[Pattern], num_items: int) -> None:
    seen: set[tuple[int, ...]] = set()
    for pattern in patterns:
        if pattern.itemset in seen:
            raise ValueError(f"Duplicate planted pattern found: {pattern.itemset}")
        seen.add(pattern.itemset)
        if not (0.0 < pattern.target_support <= 1.0):
            raise ValueError(f"Support must be in (0, 1], got {pattern.target_support}.")
        for item in pattern.itemset:
            if item < 1 or item > num_items:
                raise ValueError(
                    f"Pattern {pattern.name} contains out-of-range item {item} for vocabulary size {num_items}."
                )

    for i, left in enumerate(patterns):
        for j, right in enumerate(patterns):
            if i >= j:
                continue
            if set(left.itemset).issubset(set(right.itemset)) or set(right.itemset).issubset(set(left.itemset)):
                raise ValueError(
                    "Planted patterns cannot be subset-related in this implementation, because subset "
                    "patterns would automatically inherit support from their supersets and break exact "
                    "ground-truth control."
                )


def _pattern_sizes_from_cfg(cfg: dict) -> list[int]:
    num_patterns = int(cfg.get("num_patterns", DEFAULT_PATTERN_GENERATION["num_patterns"]))
    raw_sizes = cfg.get("pattern_sizes", DEFAULT_PATTERN_GENERATION["pattern_sizes"])
    if isinstance(raw_sizes, int):
        return [int(raw_sizes)] * num_patterns
    sizes = [int(x) for x in raw_sizes]
    if len(sizes) < num_patterns:
        sizes = sizes + [sizes[-1]] * (num_patterns - len(sizes))
    return sizes[:num_patterns]


def generate_seed_patterns(num_items: int, pattern_cfg: dict, rng) -> list[Pattern]:
    cfg = {**DEFAULT_PATTERN_GENERATION, **(pattern_cfg or {})}
    num_patterns = int(cfg["num_patterns"])
    sizes = _pattern_sizes_from_cfg(cfg)
    support_low, support_high = cfg["support_range"]
    overlap = float(cfg.get("overlap", 0.0))
    if not (0.0 <= overlap <= 1.0):
        raise ValueError("Pattern overlap must be in [0, 1].")

    available_items = list(range(1, num_items + 1))
    rng.shuffle(available_items)
    used_items: list[int] = []
    patterns: list[Pattern] = []
    cursor = 0

    for idx in range(num_patterns):
        size = sizes[idx]
        shared_count = min(len(used_items), int(round(size * overlap)))
        shared = []
        if shared_count > 0:
            shared = list(rng.choice(used_items, size=shared_count, replace=False))
        needed_new = size - len(shared)
        if cursor + needed_new > len(available_items):
            raise ValueError(
                "Not enough unused items remain to generate the requested number of patterns with the "
                "chosen overlap and pattern sizes. Increase num_items or reduce the pattern load."
            )
        new_items = available_items[cursor : cursor + needed_new]
        cursor += needed_new
        itemset = _normalize_itemset(shared + new_items)
        used_items.extend(new_items)
        target_support = float(rng.uniform(support_low, support_high))
        patterns.append(
            Pattern(
                name=f"X{idx + 1}",
                itemset=itemset,
                target_support=target_support,
                expansion_pool_size=int(cfg.get("expansion_pool_size", 5)),
                expansion_strength=float(cfg.get("expansion_strength", 0.55)),
            )
        )
    validate_pattern_family(patterns, num_items)
    return patterns


def patterns_from_config(cfg: dict, rng) -> list[Pattern]:
    num_items = int(cfg["num_items"])
    explicit_patterns = cfg.get("ground_truth", [])
    pattern_cfg = cfg.get("pattern_generation", {})

    if explicit_patterns:
        patterns: list[Pattern] = []
        for index, entry in enumerate(explicit_patterns, start=1):
            name = entry.get("name", f"X{index}")
            patterns.append(
                Pattern(
                    name=name,
                    itemset=_normalize_itemset(entry["itemset"]),
                    target_support=float(entry["target_support"]),
                    expansion_pool_size=int(entry.get("expansion_pool_size", pattern_cfg.get("expansion_pool_size", 5))),
                    expansion_strength=float(entry.get("expansion_strength", pattern_cfg.get("expansion_strength", 0.55))),
                    role=str(entry.get("role", "normal")),
                    target_utility=entry.get("target_utility"),
                )
            )
        validate_pattern_family(patterns, num_items)
        return patterns

    if not pattern_cfg.get("auto_generate", False):
        raise ValueError(
            "No explicit ground_truth was provided and pattern_generation.auto_generate is false."
        )
    return generate_seed_patterns(num_items=num_items, pattern_cfg=pattern_cfg, rng=rng)


def assign_expansion_pools(patterns: list[Pattern], num_items: int, rng) -> None:
    planted_items = set().union(*(set(p.itemset) for p in patterns)) if patterns else set()
    available = [item for item in range(1, num_items + 1) if item not in planted_items]
    rng.shuffle(available)

    cursor = 0
    for pattern in patterns:
        size = pattern.expansion_pool_size
        if size <= 0:
            pattern.expansion_pool = []
            continue
        if cursor + size > len(available):
            pool = available[cursor:] + available[: max(0, size - (len(available) - cursor))]
            cursor = max(0, size - (len(available) - cursor))
        else:
            pool = available[cursor : cursor + size]
            cursor += size
        pattern.expansion_pool = sorted({int(x) for x in pool if int(x) not in pattern.itemset_set})


def serializable_patterns(patterns: list[Pattern]) -> list[dict]:
    return [
        {
            "name": pattern.name,
            "itemset": list(pattern.itemset),
            "target_support": pattern.target_support,
            "support_count": pattern.support_count,
            "expansion_pool": pattern.expansion_pool,
            "expansion_strength": pattern.expansion_strength,
            "role": pattern.role,
            "target_utility": pattern.target_utility,
        }
        for pattern in patterns
    ]
